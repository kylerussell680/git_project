import numpy as np

def valueiteration(S, A, P, R, threshold, gamma):

    V = np.zeros(len(S))
    V_update = np.zeros(len(S))
    k = 0
    delta = np.inf

    while delta > threshold:
        delta = 0
        k += 1
        
        for s in S:
            best_v = -np.inf
            
            for a in A:
                exp_v = 0
                
                for s_next in S:
                    exp_v += P(s_next, s, a) * V[s_next]
                
                v = R(s, a) + gamma * exp_v
                
                if v > best_v:
                    best_v = v

            V_update[s] = best_v

            delta = max(delta, abs(V_update[s] - V[s]))
        
        V = V_update.copy()

    return V, k
