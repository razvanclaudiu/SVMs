# Implementation of Support Vector Machines

## Theoretical Recap of Support Vector Machines

The Support Vector Machine is a supervised learning algorithm used primarily for classification. Its specific objective is to discover the optimal hyperplane that maximizes the geometric distance between distinct classes.

The main concept of the SVM is the margin. In an $n$-dimensional feature space, infinite hyperplanes might separate linearly separable data. The SVM identifies the unique hyperplane that maintains the largest possible perpendicular distance to the nearest data points of either class.

These data points are called Support Vectors. The position of the decision boundary is determined exclusively by them, rendering the vast majority of the dataset geometrically irrelevant to the final solution.

Mathematically, we define the decision boundary as a hyperplane:

$$f(x) = \langle w, x \rangle + b = 0$$

To make the optimization problem solvable, we force the support vectors to lie exactly on the "edges" of the margin, such that their function output is $\pm 1$. Under this assumption, the geometric width of the margin is given by $r = \frac{1}{||w||}$. To maximize the margin distance $r$, the algorithm must minimize the squared norm of the weight vector, $\frac{1}{2}||w||^2$.

If we strictly enforce the constraint that no data points may lie inside the margin, we obtain a Hard Margin SVM. This approach assumes perfect linear separability. In real-world scenarios, where data contains noise or overlapping classes, a Hard Margin approach is infeasible or results in severe overfitting.

To address this, the algorithm utilizes a Soft Margin formulation. This introduces slack variables ($\xi_n$) which allow specific data points to violate the margin constraint by a measured amount. The optimization goal thus shifts from strictly maximizing the margin to finding an optimal balance between a wide margin and low classification error.

This trade-off is formalized using the Hinge Loss function, defined as:

$$l(t) = \max\{0, 1 - t\}$$

Here, $t$ is the classification score $y_n(\langle w, x_n \rangle + b)$. If a point is correctly classified and safely outside the margin ($t \geq 1$), the loss is zero. If the point passes the margin ($0 \leq t < 1$) or is misclassified ($t < 0$), the loss increases linearly.

The final objective function combines the margin goal (the regularizer) and the the loss (error term):

$$\min_{w,b} \underbrace{\frac{1}{2}||w||^2}_{\text{regularizer}} + \underbrace{C \sum_{n=1}^{N} \max\{0, 1 - y_n(\langle w, x_n \rangle + b)\}}_{\text{error term}}$$

The term $\frac{1}{2}||w||^2$ ensures geometric stability by pushing for a wider margin. The hyperparameter **$C$** controls the sensitivity to error. A Large $C$ imposes a high penalty for non-zero slack, forcing the model to classify training points correctly at the expense of margin width. A Small $C$ prioritizes the regularizer (wider margin), accepting more misclassifications to improve generalization.

## Derivation of the Update Rule of Gradient Descent

![Derivation of the Update Rule of Gradient Descent](images/derivative.png)

The update rule is different for correctly classified and misclassified points because the hinge loss itself is different in those two regions. The hinge loss is defined as $\max(0, 1 - y_i(w^\top x_i + b))$, which means a point only contributes to the loss, and therefore to the gradient, when it is misclassified or too close to the decision boundary, meaning ($y_i(w^\top x_i + b) < 1$). If a point has a margin of at least 1, the hinge loss becomes zero, so the gradient from that point is also zero. In other words, correctly classified points outside the margin don’t affect model anymore because they already satisfy the SVM objective of having a large enough margin.

For misclassified or weakly classified points, when the margin is below 1, the hinge loss is positive and the gradient includes an additional term $(-C y_i x_i)$, which actively moves the decision boundary to better classify that point. This means misclassified points influence the update by pulling $w$ and $b$ in a direction that increases their margin. Correctly classified points only contribute weight decay, while misclassified points contribute both the decay and a corrective force. So the update rule behaves differently because only the points violating the margin generate a non-zero hinge gradient.

## Results of Experiments
We developed a custom utility function, `run_svm_experiment`, to benchmark our `LinearSVMCustom` against Scikit-Learn's `LinearSVC`. To ensure identical objective functions, we configured the reference model with `loss='hinge'`, `penalty='l2`', and `dual=True`. We also scaled `max_iter` to five times the number of epochs to guarantee convergence. We validated performance using both synthetic datasets and the Iris dataset.

### Syntetic Data - Experiment 1

#### 1. Data Setup and Preparation 

For this first experiment, we generated a binary classification dataset with 200 samples and two features, creating two distinct clusters with a clear level of separation. To prepare the data for the SVM, we split it into a 70% training set for learning and a 30% testing set for evaluation. We also converted the class labels to -1 and 1 and scaled the features using a standard scaler to ensure they had an average of zero, which helps the mathematical optimization run smoothly and efficiently.

#### 2. Hyperparameters Configuration

We configured the Custom SVM hyperparameters to balance stability and performance. We selected a regularization parameter (C) of 10.0 to heavily penalize errors and a learning rate of 0.01 to ensure the model converges to a good solution without overshooting. The training process ran for 500 epochs using mini-batches of 32 samples, giving the model time to stabilize its weights while keeping the computation fast and efficient.

#### 3. Results

The results confirm that our custom implementation is  effective, achieving a perfect accuracy of 1.0000 on the test set. This result is identical to the 1.0000 accuracy achieved by the Scikit-Learn LinearSVC, meaning our model performs well.

Visually, the decision boundaries were nearly indistinguishable, showing that our custom optimization successfully learned to separate the two classes with high precision.

![Syntetic Data - Experiment 1 CustomSVM ](images/synthetic_data_experiment1_custom_svm.png)

![Syntetic Data - Experiment 1 LinearSVM ](images/synthetic_data_experiment1_sklearn_svm.png)

### Syntetic Data - Experiment 2

#### 1. Data Setup and Preparation 

We generated 800 samples with an increased standard deviation (cluster_std=2.5) to introduce  class overlap. We maintained the same train-test split ratio as the previous experiment.

#### 2. Hyperparameters Configuration

To ensure a controlled comparison, we retained the identical configuration from Experiment 1.

#### 3. Results 

Both models achieved an identical accuracy of 0.9875. As shown in the visualizations, our LinearSVMCustom produced a decision boundary similar to the Scikit-Learn baseline, effectively handling the noisy, non-separable data.

![Syntetic Data - Experiment 2 CustomSVM ](images/synthetic_data_experiment2_custom_svm.png)

![Syntetic Data - Experiment 2 LinearSVM ](images/synthetic_data_experiment2_sklearn_svm.png)


### Syntetic Data - Experiment 3

#### 1. Data Setup and Preparation 

We utilized the same dataset from Experiment 2 but increased the test split to 40% (0.4). This adjustment allows for a more concrete evaluation of generalization to unseen data.

#### 2. Hyperparameters Configuration

We modified the configuration, setting `C=0.1`, `learning_rate=0.01`, and `n_epochs=1000`.
The new C increase regularization, prioritizing a wider margin over minimizing training errors. This adjustment should reduce the potential of overfitting and test the model's ability to generalize to the larger portion of unseen data.

#### 3. Results 

Our `LinearSVMCustom` achieved an accuracy of `0.9875`, slightly outperforming the Scikit-Learn baseline of `0.9844`. The visualizations confirm the effect of the lower C value: both the custom model and Scikit-Learn display wider margins compared to the previous experiment.

Despite the noise, our custom implementation maintained a stable boundary that generalized better on this specific split.

![Syntetic Data - Experiment 3 CustomSVM ](images/synthetic_data_experiment3_custom_svm.png)

![Syntetic Data - Experiment 3 LinearSVM ](images/synthetic_data_experiment3_sklearn_svm.png)

### Iris Data - Experiment 1

#### 1. Data Setup and Preparation 

For the experiemnts on the Iris dataset, we are starting by separating the Setosa and Versicolor classes for this test. Since these classes are linearly separable, they provide an ideal baseline for verifying that our solver converges correctly on simple tasks. We split the dataset into a 70% training set and a 30% testing set.

#### 2. Hyperparameters Configuration

For the hyperparamters, we selected a relatively high regularization parameter to penalize misclassifications heavily, effectively aiming for a "hard margin" solution. Because we knew the Setosa and Versicolor classes are linearly separable, this configuration allowed us to verify that the model would correctly find the perfect dividing line without needing significant regularization to handle noise.

#### 3. Results

Both our `LinearSVMCustom` and the `Scikit-Learn` baseline achieved perfect accuracy, as expected with linearly separable data. The visualizations for our custom model and the Scikit-Learn reference show a decision boundary that perfectly divides the classes without error. This results confirm our conclusions from the first synthetic experiment.

![Iris Data - Experiment 1 CustomSVM ](images/iris_data_experiment1_custom_svm.png)

![Iris Data - Experiment 1 LinearSVM ](images/iris_data_experiment1_sklearn_svm.png)

### Iris Data - Experiment 2

#### 1. Data Setup and Preparation 

We selected the Versicolor and Virginica classes for this experiment. These classes are not linearly separable, which presents a more complex optimization challenge. 

We maintained the same data split ratio as the previous experiment.

#### 2. Hyperparameters Configuration

We started with a moderate regularization parameter and a conservative learning rate (0.005) to establish a standard baseline. Our goal was to achieve a balanced decision boundary that acts as a middle ground, neither penalizing errors too strictly nor ignoring them entirely.

#### 3. Results

Our `LinearSVMCustom` and the `Scikit-Learn` baseline achieved an identical accuracy of 0.9000. The decision boundaries for our custom model and Scikit-Learn are very similar. Because the data is not linearly separable, both models correctly identify a boundary that accepts some misclassification in exchange for a wider, more generalizable margin.

![Iris Data - Experiment 2 CustomSVM ](images/iris_data_experiment2_custom_svm.png)

![Iris Data - Experiment 2 LinearSVM ](images/iris_data_experiment2_sklearn_svm.png)

### Iris Data - Experiment 3

#### 1. Data Setup and Preparation 

We utilized the same dataset and split ratio as Experiment 2.

#### 2. Hyperparameters Configuration

We lowered the regularization parameter to `C=0.05` and slightly increased the learning rate to `0.01`

By reducing `C`, we forced the model to prioritize a wider margin over minimizing training error. This soft margin approach focuses on the overall pattern in the overlapping data instead of trying to fit the noisy points exactly.


#### 3. Results

Our `LinearSVMCustom` achieved an accuracy of `0.9000`, outperforming the Scikit-Learn baseline which dropped to 0.8667. This difference does not imply our implementation is better, rather, it reflects differences in optimization solvers. Our model settled on a slightly different boundary that happened to align better with this specific test split.

![Iris Data - Experiment 3 CustomSVM ](images/iris_data_experiment3_custom_svm.png)

![Iris Data - Experiment 3 LinearSVM ](images/iris_data_experiment3_sklearn_svm.png)

### Iris Data - Experiment 4

#### 1. Data Setup and Preparation 

We utilized the same dataset and split ratio as Experiment 2.

#### 2. Hyperparameters Configuration

We increased the regularization parameter to `C=100.0` and reduced the learning rate to `0.001`. By significantly raising C, we attempted to force a "harder margin," penalizing misclassifications heavily. 

We lowered the learning rate to help stabilize the training process under these stricter constraints, preventing the model from overshooting the optimal boundary.

#### 3. Results

Our `LinearSVMCustom` maintained an accuracy of 0.9000, whereas the `Scikit-Learn` baseline is 0.8333. The visualizations show that despite the pressure to fit the training data perfectly, our custom model retained a generalizable boundary, while the baseline likely overfitted to the training noise, hurting its test performance.

![Iris Data - Experiment 4 CustomSVM ](images/iris_data_experiment4_custom_svm.png)

![Iris Data - Experiment 4 LinearSVM ](images/iris_data_experiment4_sklearn_svm.png)

In the experiments 2, 3 and 4, we tested both models across balanced, soft, and hard margin cases (C values of 1.0, 0.05, and 100.0). Our `LinearSVMCustom` demonstrated stability, having a constant `0.9000` accuracy. In contrast, `Scikit-Learn` was highly sensitive to hyperparameter changes, dropping to 0.8667 and 0.8333 in different settings.

### Conclusions

Across all synthetic and Iris experiments, our model produced decision boundaries that were consistently similar to those of the Scikit-Learn baseline, confirming the correctness of both the theoretical derivation and the update rules. The performance results show that our implementation achieves comparable accuracy in linearly separable settings and maintains stable generalization even in noisy or non-separable scenarios.