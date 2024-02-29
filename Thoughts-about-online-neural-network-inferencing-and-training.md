## Inferencing
* For climate, the tool you use likely depends on:
  - How large the model is and
  - How often you call it
* Latency of the neural network call is important
  1. Very large model called very infrequently
     * Consider off-node farm of python tasks
     * Pros:
       - Can use exactly the same code you likely used to train (very low bug potential)
       - Uses custom NN-specific hardware and libraries easily
     * Cons:
       - Quite high MPI bandwidth costs
       - That latency of inferencing needs to be amortized by large models and infrequent calling
  2. Medium sized model called somewhat infrequently
     * Consider C++ libraries like PyTorch and TensorFlow
     * Pros:
       - Uses custom NN-specific hardware and libraries easily
       - Can directly read model HDF5 dumps from frameworks (low bug potential)
     * Cons:
       - Many of these are natively made for Nvidia only
       - Therefore, there are portability concerns for AMD and Intel GPUs
       - Data and model movement semantics are not easy to understand
       - Loading data directly from GPU memory can be challenging
  3. Very small model called very frequently (such as every grid point every time step)
     * Custom libraries that do single-kernel or even in-kernel inerencing
     * Pros:
       - Model, inputs, and outputs are already on the GPU
       - Single-kernel or even in-kernel inferencing for little to no latency
       - Very clear performance characteristics and data/model flow semantics
     * Cons:
       - You may need to define the model yourself with template and read data in from files (higher bug potential)
       - Might be more challenging to use NN-specific hardware and libraries
       - Any automated model creation & weight reading requires pre-processing steps or Just In Time (JIT) compilation
       - Pre-processing adds to workflow concerns, and JIT harms performance for the first model inference call

* Portable Online Neural Network Inferencing (PONNI) is a nascent custom low-latency library
```C++

```