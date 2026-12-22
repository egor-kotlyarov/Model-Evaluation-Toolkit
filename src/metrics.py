def model_info(model):
    cnt_params = 0
    cnt_train_params = 0
    memory = 0
    
    for param in model.parameters():
        num_elements = param.numel()
        cnt_params += num_elements
        memory += num_elements * param.element_size()
        
        if param.requires_grad:
            cnt_train_params += num_elements
            
    return {
        'parameters': cnt_params,
        'trainable_parameters': cnt_train_params,
        'parameter_memory': memory
    }
