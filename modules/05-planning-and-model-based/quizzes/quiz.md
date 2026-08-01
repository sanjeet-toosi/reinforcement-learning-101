# Quiz — Module 05: Planning & Model-Based

1. What does an environment model predict?
2. How does planning differ from model-free RL?
3. List the three operations Dyna-Q performs after each real transition.
4. What algorithm is Dyna-Q with \(n=0\)?
5. During a planning step, where do \((r,s')\) come from?
6. Why sample only previously observed \((s,a)\) pairs?
7. Name one reason Dyna can lose on **wall-clock** while winning on **env steps**.
8. Give one way a bad model hurts planning.
9. Does Dyna eliminate the need for exploration in the real env? Why/why not?
10. True or false: a model must be a deep neural network.

<details>
<summary>Answers</summary>

1. Next-state / reward (distribution) given \((s,a)\).  
2. Planning improves \(Q\)/\(\pi\) using simulated experience from a model; model-free uses only real transitions.  
3. Direct Q update; model update; \(n\) simulated Q updates.  
4. Q-learning.  
5. The model (not the real environment).  
6. Tabular model only has reliable entries for visited pairs.  
7. Each real step runs \(n\) extra backups — more CPU.  
8. Simulated backups rehearse wrong dynamics → wrong \(Q\).  
9. No — must still visit new \((s,a)\) in reality to fill the model and explore.  
10. False.

</details>
