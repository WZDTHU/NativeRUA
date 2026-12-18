"""Small, explicit metre/wxyz pose operations; no simulator dependencies."""
import math


def vector(values, size):
    result = [float(x) for x in values]
    if len(result) != size or not all(math.isfinite(x) for x in result):
        raise ValueError(f'expected {size} finite numbers')
    return result


def norm(v):
    return math.sqrt(sum(x*x for x in v))


def quaternion(q):
    q = vector(q, 4)
    length = norm(q)
    if length < 1e-12:
        raise ValueError('zero quaternion')
    return [x / length for x in q]


def pose(value):
    if not isinstance(value, dict) or set(value) != {'position_m', 'quaternion_wxyz'}:
        raise ValueError('pose requires position_m and quaternion_wxyz')
    return {'position_m': vector(value['position_m'], 3),
            'quaternion_wxyz': quaternion(value['quaternion_wxyz'])}


def multiply(a, b):
    w,x,y,z = a; v,i,j,k = b
    return [w*v-x*i-y*j-z*k, w*i+x*v+y*k-z*j,
            w*j-x*k+y*v+z*i, w*k+x*j-y*i+z*v]


def conjugate(q):
    return [q[0], -q[1], -q[2], -q[3]]


def rotate(q, xyz):
    return multiply(multiply(q, [0., *xyz]), conjugate(q))[1:]


def errors(actual, target):
    linear = norm([a-b for a,b in zip(actual['position_m'], target['position_m'])])
    dot = abs(sum(a*b for a,b in zip(quaternion(actual['quaternion_wxyz']),
                                   quaternion(target['quaternion_wxyz']))))
    return linear, 2*math.acos(min(1., dot))


def waypoint(actual, target, max_translation, max_rotation):
    distance, angle = errors(actual, target)
    t = min(1., max_translation/max(distance, 1e-12))
    position = [a+t*(b-a) for a,b in zip(actual['position_m'], target['position_m'])]
    qa, qb = quaternion(actual['quaternion_wxyz']), quaternion(target['quaternion_wxyz'])
    dot = sum(a*b for a,b in zip(qa, qb))
    if dot < 0:
        qb, dot = [-x for x in qb], -dot
    fraction = min(1., max_rotation/max(angle, 1e-12))
    if dot > .9995:
        q = quaternion([a+fraction*(b-a) for a,b in zip(qa, qb)])
    else:
        theta = math.acos(min(1., dot)); denominator = math.sin(theta)
        q = [(math.sin((1-fraction)*theta)*a+math.sin(fraction*theta)*b)/denominator
             for a,b in zip(qa, qb)]
    return {'position_m': position, 'quaternion_wxyz': q}


def transform(matrix, point):
    return [sum(matrix[i][j]*point[j] for j in range(3))+matrix[i][3] for i in range(3)]
