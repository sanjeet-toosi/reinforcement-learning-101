# Quiz — Module 02

Answer without looking anything up.

1. Write the Bellman expectation equation for \(v_\pi(s)\).
2. Write the Bellman optimality equation for \(v_*(s)\).
3. What operator does one sweep of iterative policy evaluation apply?
4. State the policy improvement theorem in one or two sentences.
5. Give the value-iteration update for \(V(s)\).
6. Name one concrete difference between policy iteration and value iteration.

<details>
<summary>Answers</summary>

1. \(v_\pi(s)=\sum_a\pi(a|s)\big[r(s,a)+\gamma\sum_{s'}P(s'|s,a)v_\pi(s')\big]\).  
2. \(v_*(s)=\max_a\big[r(s,a)+\gamma\sum_{s'}P(s'|s,a)v_*(s')\big]\).  
3. The Bellman expectation operator \(T^\pi\).  
4. Taking a policy greedy w.r.t. \(q_\pi\) yields \(v_{\pi'}\ge v_\pi\) everywhere; if equal everywhere, \(\pi\) is optimal.  
5. \(V(s)\leftarrow\max_a[R(s,a)+\gamma\sum_{s'}P(s'|s,a)V(s')]\).  
6. PI alternates (near) complete evaluation of a fixed \(\pi\) with greedy improvement; VI repeatedly applies \(T^*\) without maintaining an explicit policy until the end.

</details>
