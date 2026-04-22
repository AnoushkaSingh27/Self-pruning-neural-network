#  Self-Pruning Neural Network

##  Overview
This project implements a **self-pruning neural network** for image classification on the CIFAR-10 dataset.  
The model learns to remove its own unnecessary connections during training using **learnable gate parameters**.

---

##  Key Idea

Each weight \( w \) is associated with a learnable gate \( g \).  
The effective weight becomes:

w_eff = w * sigmoid(g)

- If sigmoid(g) ≈ 1 → connection is **active**
- If sigmoid(g) ≈ 0 → connection is **pruned**

---

##  Why L1 Penalty Encourages Sparsity

We add an L1 regularization term on the gate values:

Sparsity Loss = sum(sigmoid(g))

### Intuition:
- L1 penalty encourages values to shrink toward **zero**
- Since gate values are between 0 and 1, minimizing this pushes many gates toward 0
- When a gate approaches 0 → its corresponding weight is effectively removed

### Result:
- Many connections become inactive
- The network becomes **sparse**
- Only important connections are retained

---

##  Results

| Lambda (λ) | Test Accuracy (%) | Sparsity Level (%) |
|------------|------------------|--------------------|
| 1e-2       | 53.59            | 35.30              |
| 5e-2       | 53.13            | 40.43              |
| 1e-1       | 53.68            | 45.48              |

---

##  Observations

- Increasing λ → increases sparsity  
- Accuracy remains relatively stable (~53%)  
- Demonstrates a good trade-off between **compression and performance**

---

##  Gate Value Distribution

The plot below shows the distribution of gate values for the best model (λ = 0.1):

- Large spike near **0** → pruned connections  
- Cluster away from 0 (near 1) → important connections  

![Gate Distribution](final_gate_distribution.png)

---

##  Conclusion

The model successfully:
- Learns which connections are unnecessary
- Reduces network complexity
- Maintains competitive accuracy

This shows that pruning can be **learned during training**, without a separate pruning step.

---

##  How to Run

```bash
python self_pruning.py