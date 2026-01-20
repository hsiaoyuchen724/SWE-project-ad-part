import numpy as np
from types import SimpleNamespace
from typing import Callable

import model
import solver
from fvm import spatial_operator as spatial_operator


def initial_S(Q: np.ndarray):
    S = np.zeros_like(Q)

    S[0] = Q[0] / np.max(Q[0])

    S[1] = -S[0]
    return S

def sgn(n: float):
    if n>0:
        return 1
    elif n<0:
        return -1
    else:
        return 0


def partial_alpha(Q: np.ndarray, param: SimpleNamespace, idx: int):
    v = []
    g = param.physics.g
    for i in range(idx-1, idx+2):
        v.append(model.max_abs_eigenvalue(Q[:,i], param))
        
    
    if v[0]>v[1]:
        b, h, u, hinv = model.get_primitives(Q[:,idx-1], param)
        dal = np.array([[-sgn(u)*u*hinv+0.5*np.sqrt(g*hinv), sgn(u)*hinv], [0, 0]])
    elif v[0]<v[1]:
        b, h, u, hinv = model.get_primitives(Q[:,idx], param)
        dal = np.array([[0, 0], [-sgn(u)*u*hinv+0.5*np.sqrt(g*hinv), sgn(u)*hinv]])
    else:
        b, h, u, hinv = model.get_primitives(Q[:,idx-1], param)
        dal = np.array([[-sgn(u)*u*hinv+0.5*np.sqrt(g*hinv), sgn(u)*hinv], [0, 0]])
        b, h, u, hinv = model.get_primitives(Q[:,idx], param)
        dal[1] = np.array([-sgn(u)*u*hinv+0.5*np.sqrt(g*hinv), sgn(u)*hinv])
        dal *= 0.5

    if v[1]>v[2]:
        b, h, u, hinv = model.get_primitives(Q[:,idx], param)
        dar = np.array([[-sgn(u)*u*hinv+0.5*np.sqrt(g*hinv), sgn(u)*hinv], [0, 0]])
    elif v[1]<v[2]:
        b, h, u, hinv = model.get_primitives(Q[:,idx+1], param)
        dar = np.array([[0, 0], [-sgn(u)*u*hinv+0.5*np.sqrt(g*hinv), sgn(u)*hinv]])
    else:
        b, h, u, hinv = model.get_primitives(Q[:,idx], param)
        dar = np.array([[-sgn(u)*u*hinv+0.5*np.sqrt(g*hinv), sgn(u)*hinv], [0, 0]])
        b, h, u, hinv = model.get_primitives(Q[:,idx+1], param)
        dar[1] = np.array([-sgn(u)*u*hinv+0.5*np.sqrt(g*hinv), sgn(u)*hinv])
        dar *= 0.5

    
    return max(v[0],v[1]), max(v[1],v[2]), dal, dar


def partial_dQ(Q: np.ndarray, param: SimpleNamespace, dx: float, idx: int):
    g = param.physics.g
    ql, qm ,qr = Q[:,idx-1], Q[:,idx], Q[:,idx+1]
    bm, hm ,um, hminv = model.get_primitives(qm, param)
    qls = 0.5*(ql+qm)
    bls, hls, uls, hlsinv = model.get_primitives(qls, param)
    qml = qm-ql
    bml, hml, uml, hmlinv = model.get_primitives(qml, param)
    qrs = 0.5*(qm+qr)
    brs, hrs, urs, hrsinv = model.get_primitives(qrs, param)
    qrm = qr-qm
    brm, hrm, urm, hrminv = model.get_primitives(qrm, param)
    alpha_l, alpha_r, dal, dar = partial_alpha(Q, param, idx)
    A = -0.5 / dx * np.array([[0, 0, 0], [-alpha_l, dal[0,0]*(bml+hml)-alpha_l, dal[0,1]*(bml+hml)-1], 
                              [-g*hls, 0.5*g*bml+(uls*uls*hlsinv+0.5*g)*hml+uls*uls-g*hls+(-uls*hlsinv+dal[0,0])*hml*uml,
                               -uls*hml*hlsinv+(hlsinv+dal[0,1])*hml*uml-2*uls-alpha_l]])
    B = -0.5 / dx * np.array([[0, 0, 0], [alpha_l, dal[1,0]*(bml+hml)+alpha_l, dal[1,1]*(bml*hml)+1],
                              [g*hls, 0.5*g*bml+(uls*uls*hlsinv+0.5*g)*hml-uls*uls+g*hls+(-uls*hlsinv+dal[1,0])*hml*uml,
                               -uls*hml*hlsinv+(hlsinv+dal[1,1])*hml*uml+2*uls+alpha_l]])
    B += -0.5 / dx * np.array([[0, 0, 0], [alpha_r, -dar[0,0]*(brm+hrm)+alpha_r, -dar[0,1]*(brm+hrm)-1],
                               [-g*hrs, 0.5*g*brm+(urs*urs*hrsinv+0.5*g)*hrm+urs*urs-g*hrs+(-urs*hrsinv-dar[0,0])*hrm*urm,
                               -urs*hrm*hrsinv+(hrsinv-dar[0,1])*hrm*urm-2*urs+alpha_r]])
    C = -0.5 / dx * np.array([[0, 0, 0], [-alpha_r, -dar[1,0]*(brm+hrm)-alpha_r, -dar[1,1]*(brm+hrm)+1],
                              [g*hrs, 0.5*g*brm+(urs*urs*hrsinv+0.5*g)*hrm-urs*urs+g*hrs+(-urs*hrsinv-dar[1,0])*hrm*urm,
                               -urs*hrm*hrsinv+(hrsinv-dar[1,1])*hrm*urm+2*urs-alpha_r]])
    v = g * param.physics.n**2 * np.abs(um) * np.power(hm, -7/3)
    B[2,1] += 10/3  * um * v
    B[2,2] += -2 * v

    return A, B, C




def compute_dt_with_idx(Q: np.ndarray, dx: float, param: SimpleNamespace):
    max_eigenvalue = model.max_abs_eigenvalue(Q[:, 0], param)
    m = 0
    for i in range(Q.shape[1]):
        v = model.max_abs_eigenvalue(Q[:, i], param)
        if v > max_eigenvalue:
            max_eigenvalue = v
            m = i
    return param.solver.CFL * dx / max_eigenvalue, m


def F(Q: np.ndarray, S: np.ndarray, param: SimpleNamespace, dx: float):
    N = Q.shape[1]
    Fk = np.zeros_like(Q)
    for i in range(1,N-1):
        A, B, C = partial_dQ(Q, param, dx, i)
        Fk[:,i] = A @ S[:,i-1] + B @ S[:,i] + C @ S[:,i+1]
    Fk[:,0] = Fk[:,1]
    Fk[:,-1] = Fk[:, -2]
    return Fk


def dt_dH(Q: np.ndarray, S: np.ndarray, param: SimpleNamespace, dx: float, dt: float, m: int):
    g = param.physics.g
    b, h, u, hinv = model.get_primitives(Q[:,m], param)
    return -param.solver.CFL * dx / ((np.abs(u)+np.sqrt(g*h))**2) * ((-np.abs(u)*hinv+0.5*np.sqrt(g*hinv))*S[1,m] + sgn(u)*hinv*S[2,m])


def update_S(Q: np.ndarray, S: np.ndarray, param: SimpleNamespace, dx: float, dt: float, dtdH: float):
    Fk = F(Q, S, param, dx)
    dQ = spatial_operator(Q, dx, dt, param)
    S += dt*Fk + dtdH * dQ
    return S


def compute_sensitivity_H(Q: np.ndarray, param: SimpleNamespace):
    S = initial_S(Q[0])
    K = Q.shape[0]
    dx = (param.mesh.x1-param.mesh.x0) / (param.mesh.N-1)
    rho = 1000
    sensitivity = 0
    for i in range(K-1):
        dt, m = compute_dt_with_idx(Q[i], dx, param)
        dtdH = dt_dH(Q[i], S, param, dx, dt, m)
        b, h, u, hinv = model.get_primitives(Q[i,:,-1], param)
        E = rho * h * u**2
        sensitivity += dt * rho * (-1 * u**2 * S[1,-1] + 2 * u * S[2,-1]) + E * dtdH
        S = update_S(Q[i], S, param, dx, dt, dtdH)
    
    return sensitivity