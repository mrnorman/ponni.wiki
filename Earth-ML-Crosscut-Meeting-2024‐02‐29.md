# Thoughts about online neural network inferencing and training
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
  - Can do a single-kernel or in-kernel inferencing on as many batches as you want using as many model ensembles as you want
```C++
    using ponni::load_h5_weights;
    using ponni::Matvec;
    using ponni::Bias;
    using ponni::Save_State;
    using ponni::Binop_Add;
    using ponni::create_inference_model;
    // Create layers & load weights
    bool transpose = true;   // PyTorch transposes their weight index ordering compared to Keras
    Matvec<float> matvec_1( load_h5_weights<2>( fname , "/" , "0.0.0.0.1.weight"            , transpose ) );
    Bias  <float> bias_1  ( load_h5_weights<1>( fname , "/" , "0.0.0.0.1.bias"              , transpose ) );
    Matvec<float> matvec_2( load_h5_weights<2>( fname , "/" , "0.0.0.2.sequential.0.weight" , transpose ) );
    Bias  <float> bias_2  ( load_h5_weights<1>( fname , "/" , "0.0.0.2.sequential.0.bias"   , transpose ) );
    Matvec<float> matvec_3( load_h5_weights<2>( fname , "/" , "0.0.2.sequential.0.weight"   , transpose ) );
    Bias  <float> bias_3  ( load_h5_weights<1>( fname , "/" , "0.0.2.sequential.0.bias"     , transpose ) );
    Matvec<float> matvec_4( load_h5_weights<2>( fname , "/" , "0.2.sequential.0.weight"     , transpose ) );
    Bias  <float> bias_4  ( load_h5_weights<1>( fname , "/" , "0.2.sequential.0.bias"       , transpose ) );
    Matvec<float> matvec_5( load_h5_weights<2>( fname , "/" , "2.weight"                    , transpose ) );
    Bias  <float> bias_5  ( load_h5_weights<1>( fname , "/" , "2.bias"                      , transpose ) );
    // Create an inference model to perform batched forward predictions
    auto inference = create_inference_model( matvec_1                       ,
                                             bias_1                         ,
                                             Relu        <float>( 5 , 0.1 ) ,
                                             Save_State<0,float>( 5 )       ,
                                             matvec_2                       ,
                                             bias_2                         ,
                                             Relu        <float>( 5 , 0.1 ) ,
                                             Binop_Add <0,float>( 5 )       ,
                                             Save_State<0,float>( 5 )       ,
                                             matvec_3                       ,
                                             bias_3                         ,
                                             Relu        <float>( 5 , 0.1 ) ,
                                             Binop_Add <0,float>( 5 )       ,
                                             Save_State<0,float>( 5 )       ,
                                             matvec_4                       ,
                                             bias_4                         ,
                                             Relu        <float>( 5 , 0.1 ) ,
                                             Binop_Add <0,float>( 5 )       ,
                                             matvec_5                       ,
                                             bias_5                         );
    inference.validate();  // Ensure layers match in size for inputs and outputs
    inference.print();     // Print metadata about the model, layers, trainable parameters, etc.
    // Do inferencing in a single kernel with inputs and outputs on the GPU
    auto outputs = inference.forward_batch_parallel( inputs );
    // Do inferencing inside a kernel with other computations
    yakl::c::parallel_for( YAKL_AUTO_LABEL() , yakl::c::SimpleBounds<2>(1,1) ,
                                               YAKL_LAMBDA (int ibatch, int iens) {
      // Processing and loading of inputs for this batch and model ensemble index
      model.forward_batch_parallel_in_kernel( inputs , outputs , model.params , ibatch , iens );
      // Do things with the outputs from this batch an model ensemble index
    });
```

## Online Training
* Online training for large models can be done with a python process farm
* For very small, integrated neural networks, however, it can be quite difficult
  * Often, you'll do a lot with the NN outputs before you can calculate a cost function
  * Back-propagating through a lot of arbitrary code isn't easy
    - You could rewrite in a language that allows backward-mode automatic differentiation
    - But that's very labor intensive for large amounts of code, and it may harm readability for project scientists
  * Also, Stochastic Gradient Descent relies heavily on iterating over mini-batches and **updating the model** after each mini-batch
    - Without this, the speed of convergence of GD algorithms **significantly** decreases
    - Without this, the likelihood of getting stuck in a poor local minimum also increases
    - This isn't often easy for tightly integrated NNs, which tend to operate on a single grid of data at a time
    - It's not immediately clear how one would change the model for each "mini-batch" in a generic code
* Therefore, stochastic searches are likely going to be necessary
  - But these are not often used for NNs, so the field hasn't advanced as quickly as gradient descent algorithms
  - We're talking things like Particle Swarm, Evolutionary Algorithms, Wind-Driven Optimization, Fractal searches, and things like that
* Currently, PONNI supports a native model ensemble dimension to thread over in parallel to test many different models at once for stochastic search algorithms to use
* Motivating cases include:
  - Optimizing limiting algorithms like WENO or PPM to a specific application to give the best answer
  - Optimizing local heuristics of a new physical parameterization for a specific application
  - Basically anything with relatively few tuning parameters that need to react to local conditions optimally

## Final thought on safe in-loop NN Deployment
* The safest option for NNs is to use them to predict tunable parameters of another model in a way that adapts to local conditions
  - You can put known physical bounds on the parameter
  - The ultimate project is something you can trust because it's at least **known**
  - Think of this as physics-**constrained** NNs instead of physics-**informed**
* You will inevitably see out-of-sample inputs in real deployment
* Most of our systems are non-linear and tend to **rapidly** depart from training data even with the smallest of biases
* Projecting NN predictions onto known PDEs and known parameterizations is likely the safest way to feel more confident with the end result.