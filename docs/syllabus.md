# A 14-week syllabus

The 18 lectures fit a semester of 14 weeks with one lecture and one computing session a week. In
the weeks with two notebooks, the first is the lecture and the second is worked in the computing
session.

**For whom.** First-year graduate students in chemical, materials or process engineering, and
practising engineers who plan experiments or build models from few data.

**Prerequisites.** Linear algebra, least squares, ordinary differential equations, the
reaction–diffusion problem of a catalyst pellet and the balance of a stirred tank, and Python with
NumPy. Volumes I and II of this series cover the regression background.

| Week | Subject | Lectures |
|:-:|---|---|
| 1 | Gaussian process priors and kernels | 0 |
| 2 | Gaussian process regression | 1 |
| 3 | The marginal likelihood; relevance of inputs | 2 |
| 4 | Derivative observations, boundary conditions, two-level models | 3, 4 |
| 5 | Bayesian optimization | 5 |
| 6 | Locating a boundary; batches and constraints | 6, 7 |
| 7 | Derivatives of a network; finite differences and rounding | 8, 9 |
| 8 | Physics-informed collocation | 10 |
| 9 | Boundary conditions in the trial function | 11 |
| 10 | Inverse problems | 12 |
| 11 | Rate laws by sparse regression | 13 |
| 12 | Noisy data: regression on integrals | 14 |
| 13 | Hybrid reactor models; sensitivities | 15, 16 |
| 14 | Capstone project | 17 |

## A suggested assessment

- **Weekly notebooks (35 %).** The three exercises of each lecture, handed in as an executed
  notebook. The exercises end in `assert` statements, so a submission can be checked by running it
  in a fresh kernel; the written interpretation is marked by hand.
- **Practical examination in week 7 (25 %).** On a function not seen before: fit a Gaussian
  process with a justified kernel and length-scale, report its uncertainty, and choose the next
  three measurements for a stated purpose.
- **Capstone project with an oral examination (40 %).** A sequential search or an inverse problem
  on a problem with a known answer, with a comparison against a simpler method over repeated runs;
  and a 15-minute explanation at the board of one method used in it.

## On the use of AI assistants

The exercises of this course can be completed by an AI assistant. The assessment above is designed
with that in mind: the weight is on the verification of results, on the interpretation of an
output, and on explaining a method in person. A useful rule for students is the one this book
applies to itself: a number in a report must be traceable to an output, a claim must be checked
against something independent of the code that produced it, and a comparison that rests on one
run must be repeated before it is believed.
