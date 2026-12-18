# Architecture

NativeRUA shares one agent loop, persistent Python runtime and episode harness.
Robot capabilities and native bindings describe what each device can execute.

```mermaid
flowchart TB
    subgraph H["1 · Shared episode harness"]
        Episode["HarnessEpisode<br/>startup · task context · records · finalization · cleanup"]
    end
    subgraph R["2 · Shared agent runtime"]
        Loop["AgentLoop<br/>model/tool turns and limits"]
        Model["Model client"]
        Python["PythonRuntime<br/>persistent cells · isolation · RPC"]
        Loop <--> Model
        Loop --> Python
    end
    subgraph S["3 · Public robot SDK"]
        API["Existing flat API<br/>or explicit RobotCapabilities view"]
        Common["arm · gripper · perception"]
        Optional["optional base · posture · coordinated targets"]
        API --> Common
        API --> Optional
    end
    subgraph A["4 · Environment adapter"]
        Session["Session<br/>public state · snapshots · dispatch · evidence"]
        Native["Official backend<br/>native observation/action/evaluator mapping"]
        Session <--> Native
    end
    Environment["Official benchmark environment"]
    Control["Control<br/>bounded motion and measured feedback"]
    Perception["Perception<br/>RGB-D · SAM · framed geometry"]
    Evidence["Shared Memory and Skills<br/>public evidence · recipes · capability requirements"]
    Episode --> Loop
    Python --> API
    Common --> Session
    Optional --> Session
    Native <--> Environment
    Session -. uses .-> Control
    Native -. uses .-> Control
    Session -. uses .-> Perception
    Evidence -.-> Episode
    Evidence -.-> Python
```

Solid arrows show the execution path; dotted arrows show supporting modules.
Control can run beside the adapter or inside its native process when it needs
native measurements. The diagram does not introduce additional services.

## Responsibilities and code

Module paths below are relative to `src/nativerua/`.

- **Agent runtime:** `core/agent/loop.py` handles model replies, ordered tool
  calls and turn/deadline limits. `core/runtime/` executes persistent Python
  cells and supervised RPC. Neither implements benchmark grading or robot IK.
- **Harness:** `harness/episode.py` composes the loop and runtime, prepares task
  context, archives cells/images and manages evaluation and cleanup.
- **SDK:** `robot/capabilities.py` classifies methods using explicit device
  contracts. Arm, gripper and perception are common categories; base, posture
  and coordinated execution appear only when declared. Existing desktop flat
  APIs keep their original paths. Classification is explicit opt-in and does
  not silently replace them or equate different frames and return types.
- **Control:** `robot/control/` contains existing fixed-arm implementations and
  the bounded mobile helpers in `mobile.py`. Receipts distinguish execution,
  measured arrival, error and stopping. BEHAVIOR native EEF control is not a
  calibrated grasp TCP. `wholebody.set_targets` synchronizes authored groups;
  it provides neither whole-body IK nor collision/navigation planning.
- **Perception:** `robot/perception/` contains pure-RGB camera models, image overlays,
  and multi-view projective geometry. RoboDojo runs strictly on the isolated pure-RGB
  `adapters/robodojo/clean/` stack (zero depth, zero external segmenters).
- **Adapter:** for BEHAVIOR, `adapters/behavior/session.py` maps the public SDK
  and evidence; `backend.py` binds the installed official APIs and controllers.
  Adding an environment does not require another agent loop.

`core/memory/` crosses these layers for non-RoboDojo benchmarks, retaining public
observations, actions, estimates, and hypotheses with evidence references.
Private grading remains host-side. interface checks and autonomous task
results are separate evidence.
