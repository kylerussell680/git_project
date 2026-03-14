import numpy as np

def valueiteration(S, A, P, R, threshold, gamma):
    '''
    Value iteration algothim (sychronous) for Markov Decision Processes

    Parameters
    ----------
    S : list
        set of states
    A : list
        set of actions
    P : function
        state transition function
    R : function
        reward function
    threshold : float
        threshold at which iterations stop for difference between one and the next.
    gamma : float
        discount factor, between 0.0 and 1.0.

    Returns
    -------
    V : list
        Value function
    k : integer
        num of iterations for congergence
    '''
    # Intitialise two arrays for the current and last iteration's values
    V = np.zeros(len(S))
    V_update = np.zeros(len(S))
    # Initialise iteration counter
    k = 0
    # Setup delta value to arbitraily large
    delta = np.inf

    # Termination condition
    while delta > threshold:
        delta = 0
        # Iteration counter
        k += 1
        
        # Iterate for each possible state
        for s in S:
            best_v = -np.inf
            
            # Iterate for each possible action
            for a in A:
                exp_v = 0
                
                # Calc expected value from future states
                for s_next in S:
                    exp_v += P(s_next, s, a) * V[s_next]
                
                # Update value
                v = R(s, a) + gamma * exp_v
                
                # Update best value found from best action
                if v > best_v:
                    best_v = v

            # Store best value for that state
            V_update[s] = best_v

            # Update delta with largest change between iterations
            delta = max(delta, abs(V_update[s] - V[s]))
        
        # Update value with the new iteration's value
        V = V_update.copy()

    return V, k
