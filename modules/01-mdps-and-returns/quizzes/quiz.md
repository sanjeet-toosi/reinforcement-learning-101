# Quiz — Module 01

Answer without looking anything up.

1. Write the MDP tuple and name each component in one phrase.
2. Define \(G_t\) with a sum involving \(\gamma\) and rewards.
3. What is the backward recursion that makes computing all \(G_t\) \(O(T)\)?
4. Define \(v_\pi(s)\) and \(q_\pi(s,a)\).
5. How is \(v_\pi(s)\) obtained from \(q_\pi(s,\cdot)\) and \(\pi(\cdot|s)\)?
6. In Gymnasium, if `truncated=True` but `terminated=False`, should a TD bootstrap use \(v(s')\)? Why?

<details>
<summary>Answers</summary>

1. \(\langle\mathcal{S},\mathcal{A},P,R,\gamma\rangle\) — states, actions, transitions, rewards, discount.  
2. \(G_t=\sum_{k=0}^{\infty}\gamma^k R_{t+k+1}\).  
3. \(G_t=R_{t+1}+\gamma G_{t+1}\) with \(G_T=0\), scanned backward.  
4. \(v_\pi(s)=\mathbb{E}_\pi[G_t|S_t=s]\); \(q_\pi(s,a)=\mathbb{E}_\pi[G_t|S_t=s,A_t=a]\).  
5. \(v_\pi(s)=\sum_a\pi(a|s)q_\pi(s,a)\).  
6. Yes — truncation is an artificial cutoff, not a true terminal; the remaining value is still defined.

</details>
