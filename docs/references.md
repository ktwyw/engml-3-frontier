# Suggested references

The notebooks are self-contained and do not follow any book. The books and articles below are
suggested for further study.

## Books

- C. E. Rasmussen and C. K. I. Williams, *Gaussian Processes for Machine Learning* (MIT Press,
  2006). The authors make the book freely available.
- R. Garnett, *Bayesian Optimization* (Cambridge University Press, 2023). Freely available from the
  author.
- A. I. J. Forrester, A. Sóbester and A. J. Keane, *Engineering Design via Surrogate Modelling: A
  Practical Guide* (Wiley, 2008). Kriging, co-kriging and infill criteria for engineers.
- S. L. Brunton and J. N. Kutz, *Data-Driven Science and Engineering: Machine Learning, Dynamical
  Systems, and Control*, 2nd ed. (Cambridge University Press, 2022).
- L. N. Trefethen, *Spectral Methods in MATLAB* (SIAM, 2000). Collocation with smooth basis
  functions.
- H. S. Fogler, *Elements of Chemical Reaction Engineering*, 6th ed. (Pearson, 2020). The Thiele
  modulus, effectiveness factors and the stirred tank.

## Articles

**Gaussian processes**

- M. C. Kennedy and A. O'Hagan, "Predicting the output from a complex computer code when fast
  approximations are available", *Biometrika* **87**, 1–13 (2000).
- E. Solak, R. Murray-Smith, W. E. Leithead, D. J. Leith and C. E. Rasmussen, "Derivative
  observations in Gaussian process models of dynamic systems", in *Advances in Neural Information
  Processing Systems 15* (2002).

**Bayesian optimization and active learning**

- D. R. Jones, M. Schonlau and W. J. Welch, "Efficient global optimization of expensive black-box
  functions", *J. Global Optim.* **13**, 455–492 (1998). The expected improvement.
- N. Srinivas, A. Krause, S. M. Kakade and M. W. Seeger, "Gaussian process optimization in the
  bandit setting: no regret and experimental design", in *Proc. 27th International Conference on
  Machine Learning* (2010), pp. 1015–1022. The upper confidence bound.
- B. Bryan, J. Schneider, R. C. Nichol, C. J. Miller, C. R. Genovese and L. Wasserman, "Active
  learning for identifying function threshold boundaries", in *Advances in Neural Information
  Processing Systems 18* (2005), pp. 163–170. The straddle score.
- D. Ginsbourger, R. Le Riche and L. Carraro, "Kriging is well-suited to parallelize optimization",
  in *Computational Intelligence in Expensive Optimization Problems* (Springer, 2010), pp. 131–162.
- J. R. Gardner, M. J. Kusner, Z. Xu, K. Q. Weinberger and J. P. Cunningham, "Bayesian optimization
  with inequality constraints", in *Proc. 31st International Conference on Machine Learning* (2014),
  pp. 937–945.
- B. Shahriari, K. Swersky, Z. Wang, R. P. Adams and N. de Freitas, "Taking the human out of the
  loop: a review of Bayesian optimization", *Proc. IEEE* **104**, 148–175 (2016).

**Networks, collocation and inverse problems**

- I. E. Lagaris, A. Likas and D. I. Fotiadis, "Artificial neural networks for solving ordinary and
  partial differential equations", *IEEE Trans. Neural Netw.* **9**, 987–1000 (1998). Trial
  functions that satisfy the boundary conditions.
- G.-B. Huang, Q.-Y. Zhu and C.-K. Siew, "Extreme learning machine: theory and applications",
  *Neurocomputing* **70**, 489–501 (2006). Networks with a fixed random hidden layer.
- M. Raissi, P. Perdikaris and G. E. Karniadakis, "Physics-informed neural networks: a deep
  learning framework for solving forward and inverse problems involving nonlinear partial
  differential equations", *J. Comput. Phys.* **378**, 686–707 (2019).
- G. H. Golub and V. Pereyra, "The differentiation of pseudo-inverses and nonlinear least squares
  problems whose variables separate", *SIAM J. Numer. Anal.* **10**, 413–432 (1973). Variable
  projection.
- L. Lu, P. Jin, G. Pang, Z. Zhang and G. E. Karniadakis, "Learning nonlinear operators via DeepONet
  based on the universal approximation theorem of operators", *Nat. Mach. Intell.* **3**, 218–229
  (2021).

**Rate laws from data and hybrid models**

- S. L. Brunton, J. L. Proctor and J. N. Kutz, "Discovering governing equations from data by sparse
  identification of nonlinear dynamical systems", *Proc. Natl. Acad. Sci. USA* **113**, 3932–3937
  (2016).
- H. Schaeffer and S. G. McCalla, "Sparse model selection via integral terms", *Phys. Rev. E*
  **96**, 023302 (2017).
- D. A. Messenger and D. M. Bortz, "Weak SINDy: Galerkin-based data-driven model selection",
  *Multiscale Model. Simul.* **19**, 1474–1497 (2021).
- D. C. Psichogios and L. H. Ungar, "A hybrid neural network–first principles approach to process
  modeling", *AIChE J.* **38**, 1499–1511 (1992).
- C. Rackauckas, Y. Ma, J. Martensen, C. Warner, K. Zubov, R. Supekar, D. Skinner, A. Ramadhan and
  A. Edelman, "Universal differential equations for scientific machine learning", arXiv:2001.04385
  (2020).
