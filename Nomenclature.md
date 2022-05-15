Machine Learning is notorious for overloading terms in different contexts. Below is how PONNI describes different aspects of inferencing:
* **Inference**: The "forward" or "prediction" of applying an already-trained Machine Learning model to an input to produce an output
* **Online**: Inferencing a Machine Learning model actively during a simulation, typically within a time stepping or iteration loop
* **Sample**: A single input that produces a single output by performing inferencing
* **State**: A batch of 1-D vectors at any point between layers in a model. All layers operator on batches of vectors. The batch of vectors of input values is the "input" of the model, and the batch of vectors of output values is the "output" of the model.
  - It is important to note that all states are described by a batch of 1-D vectors. Many models (convolutional neural networks for example) expect to operate on 2-D or 3-D states. In these cases, the 1-D state is considered to be the "collapsed" or "flattened" version of a 2-D or 3-D state. Layers internally reinterpret the 1-D state in multiple dimensions.
  - In practice, all states are represented as 2-D tensors: one dimension for the 1-D vector, and another dimension for the batches. The ordering of these differs depending on how one wishes to parallelize the model during runtime. More on this later down the list.
* **Layer**: A single operation performed on a model state (i.e., a single operation performed on a batch of vectors). E.g., a Keras "Dense" layer is a Matrix-vector multiplication + addition of a bias vector + application of an activation function. In PONNI, this constitutes three layers, applying each of these operations in a separate layer.
  - Each layer has a number of inputs and a number of outputs, which describes how many values are in the state vectors upon entry to and exit from the layer.
  - **Unary Operator Layers** take a single input state and apply an operation to produce a single output state
  - **Binary Operator ("Binop")  Layers** take two input states and apply an operation to produce a single output state
* **Batch**: A group of vectors
* **Model**: A collection of layers that passes states from one layer to the next until the final layer produces the batched output.
* **Batch Parallel**: Parallelize the model only over the batch dimension.
  - In Batch Parallel inferencing, the batch dimension of a "state" is the fastest varying or second dimension of the state tensor.
* **Batch-Row Parallel**: Parallelize the model over batches **and** "rows" or outputs
  - In Batch-Row Parallel inferencing, the batch dimension of a "state" is the slowest varying or first dimension of the state tensor.