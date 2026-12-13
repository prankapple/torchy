/* Torchy — PyTorch block definitions and their Python generators.
 * Every block adds the imports it needs, so a program never forgets "import torch". */
(function () {
  'use strict';
  const g = python.pythonGenerator;
  const O = python.Order;

  // ---------------------------------------------------------------- helpers
  const IMPORTS = {
    torch: 'import torch',
    nn: 'import torch.nn as nn',
    F: 'import torch.nn.functional as F',
    optim: 'import torch.optim as optim',
    data: 'from torch.utils.data import DataLoader, TensorDataset',
    tv: 'import torchvision\nimport torchvision.transforms as T',
    math: 'import math',
    plt: 'import matplotlib.pyplot as plt',
  };
  const IMPORT_ORDER = Object.keys(IMPORTS);
  function need(gen, ...keys) {
    for (const k of keys) gen.definitions_['torchy_import_' + k] = IMPORTS[k];
  }
  function v(gen, block, name) {
    return gen.getVariableName(block.getFieldValue(name));
  }
  function val(gen, block, name, order, fallback) {
    return gen.valueToCode(block, name, order === undefined ? O.NONE : order) || (fallback === undefined ? 'None' : fallback);
  }
  function num(block, name) {
    const n = Number(block.getFieldValue(name));
    return String(n);
  }
  function txt(block, name) {
    return String(block.getFieldValue(name) || '').trim();
  }
  const ident = (s, d) => (/^[A-Za-z_][A-Za-z0-9_]*$/.test(s) ? s : d);
  const shape = (s) => s.replace(/[()\[\]]/g, '').split(',').map((p) => p.trim()).filter(Boolean).join(', ') || '1';
  const pyStr = (s) => JSON.stringify(String(s));

  // Overridden finish: torch imports first, in a fixed order, and no "x = None" variable preamble.
  const baseFinish = g.finish.bind(g);
  g.finish = function (code) {
    delete this.definitions_['variables'];
    const mine = [];
    for (const k of IMPORT_ORDER) {
      const key = 'torchy_import_' + k;
      if (this.definitions_[key]) { mine.push(this.definitions_[key]); delete this.definitions_[key]; }
    }
    let out = baseFinish(code).replace(/^\s+/, '');
    if (mine.length) out = mine.join('\n') + (/^(import|from) /.test(out) ? '\n' : '\n\n') + out;
    return out;
  };
  g.INDENT = '    ';

  // ------------------------------------------------------------- block defs
  const DTYPE = [['auto', 'AUTO'], ['float', 'torch.float32'], ['integer', 'torch.int64'], ['true/false', 'torch.bool']];
  const DEFS = [
    // ---- Setup
    { type: 'torchy_seed', message0: 'set random seed %1', args0: [{ type: 'field_number', name: 'N', value: 42, min: 0, precision: 1 }], previousStatement: null, nextStatement: null, style: 'setup_blocks', tooltip: 'Makes random numbers repeatable, so every run gives the same result.' },
    { type: 'torchy_device', message0: 'use the GPU if there is one (saved as "device")', previousStatement: null, nextStatement: null, style: 'setup_blocks', tooltip: 'Picks CUDA when a GPU is available, otherwise the CPU.' },
    { type: 'torchy_device_get', message0: 'device', output: null, style: 'setup_blocks', tooltip: 'The device chosen by the "use the GPU" block.' },
    { type: 'torchy_print', message0: 'print %1 %2', args0: [{ type: 'field_input', name: 'LABEL', text: 'result:' }, { type: 'input_value', name: 'VALUE' }], inputsInline: true, previousStatement: null, nextStatement: null, style: 'setup_blocks', tooltip: 'Prints a label followed by a value.' },
    { type: 'torchy_comment', message0: '# %1', args0: [{ type: 'field_input', name: 'TEXT', text: 'my note' }], previousStatement: null, nextStatement: null, style: 'python_blocks', tooltip: 'A comment. It does nothing, it just explains the code.' },

    // ---- Tensors
    { type: 'torchy_tensor', message0: 'tensor [ %1 ] %2', args0: [{ type: 'field_input', name: 'DATA', text: '1, 2, 3' }, { type: 'field_dropdown', name: 'DTYPE', options: DTYPE }], output: null, style: 'tensor_blocks', tooltip: 'A tensor from numbers you type. Use [1, 2], [3, 4] for a 2-D tensor.' },
    { type: 'torchy_create', message0: '%1 with shape %2', args0: [{ type: 'field_dropdown', name: 'KIND', options: [['zeros', 'zeros'], ['ones', 'ones'], ['random 0..1', 'rand'], ['random normal', 'randn']] }, { type: 'field_input', name: 'SHAPE', text: '3, 4' }], output: null, style: 'tensor_blocks', tooltip: 'A new tensor of the given shape, filled with zeros, ones or random numbers.' },
    { type: 'torchy_randint', message0: 'random integers from %1 to below %2 shape %3', args0: [{ type: 'field_number', name: 'LOW', value: 0 }, { type: 'field_number', name: 'HIGH', value: 10 }, { type: 'field_input', name: 'SHAPE', text: '5' }], output: null, style: 'tensor_blocks', tooltip: 'Random whole numbers. The upper limit is not included.' },
    { type: 'torchy_arange', message0: 'count from %1 to below %2 step %3', args0: [{ type: 'field_number', name: 'START', value: 0 }, { type: 'field_number', name: 'END', value: 10 }, { type: 'field_number', name: 'STEP', value: 1 }], output: null, style: 'tensor_blocks', tooltip: 'torch.arange: evenly stepped numbers.' },
    { type: 'torchy_linspace', message0: '%1 points evenly from %2 to %3', args0: [{ type: 'field_number', name: 'N', value: 5, min: 1, precision: 1 }, { type: 'field_number', name: 'START', value: 0 }, { type: 'field_number', name: 'END', value: 1 }], output: null, style: 'tensor_blocks', tooltip: 'torch.linspace: N points from start to end, both included.' },
    { type: 'torchy_like', message0: '%1 like %2', args0: [{ type: 'field_dropdown', name: 'KIND', options: [['zeros', 'zeros_like'], ['ones', 'ones_like'], ['random 0..1', 'rand_like'], ['random normal', 'randn_like']] }, { type: 'input_value', name: 'X' }], output: null, style: 'tensor_blocks', tooltip: 'A new tensor with the same shape as another one.' },
    { type: 'torchy_eye', message0: 'identity matrix %1 × %1', args0: [{ type: 'field_number', name: 'N', value: 3, min: 1, precision: 1 }], output: null, style: 'tensor_blocks', tooltip: 'torch.eye: ones on the diagonal, zeros elsewhere.' },
    { type: 'torchy_from_list', message0: 'tensor from list %1', args0: [{ type: 'input_value', name: 'X' }], output: null, style: 'tensor_blocks', tooltip: 'Turns a Python list into a tensor.' },
    { type: 'torchy_requires_grad', message0: 'track gradients of %1', args0: [{ type: 'input_value', name: 'X' }], output: null, style: 'tensor_blocks', tooltip: 'Tells autograd to record operations on this tensor so you can call backward later. Needs a float tensor.' },

    // ---- Tensor operations
    { type: 'torchy_binop', message0: '%1 %2 %3', args0: [{ type: 'input_value', name: 'A' }, { type: 'field_dropdown', name: 'OP', options: [['+', '+'], ['−', '-'], ['×', '*'], ['÷', '/'], ['@ (matrix multiply)', '@'], ['to the power', '**'], ['=', '=='], ['>', '>'], ['<', '<']] }, { type: 'input_value', name: 'B' }], inputsInline: true, output: null, style: 'ops_blocks', tooltip: 'Element-wise math between tensors or numbers. @ is matrix multiplication.' },
    { type: 'torchy_func', message0: '%1 of %2', args0: [{ type: 'field_dropdown', name: 'FN', options: [['relu', 'relu'], ['sigmoid', 'sigmoid'], ['tanh', 'tanh'], ['exp', 'exp'], ['log', 'log'], ['sqrt', 'sqrt'], ['abs', 'abs'], ['sin', 'sin'], ['cos', 'cos'], ['round', 'round']] }, { type: 'input_value', name: 'X' }], inputsInline: true, output: null, style: 'ops_blocks', tooltip: 'Applies a function to every element.' },
    { type: 'torchy_reduce', message0: '%1 of %2 %3', args0: [{ type: 'field_dropdown', name: 'FN', options: [['sum', 'sum'], ['mean', 'mean'], ['max', 'max'], ['min', 'min'], ['std', 'std'], ['argmax', 'argmax'], ['argmin', 'argmin']] }, { type: 'input_value', name: 'X' }, { type: 'field_dropdown', name: 'DIM', options: [['overall', 'ALL'], ['along dim 0', '0'], ['along dim 1', '1'], ['along last dim', '-1']] }], inputsInline: true, output: null, style: 'ops_blocks', tooltip: 'Reduces a tensor to fewer numbers.' },
    { type: 'torchy_softmax', message0: 'softmax of %1 along dim %2', args0: [{ type: 'input_value', name: 'X' }, { type: 'field_number', name: 'DIM', value: 1, precision: 1 }], inputsInline: true, output: null, style: 'ops_blocks', tooltip: 'Turns scores into probabilities that add up to 1.' },
    { type: 'torchy_property', message0: '%1 of %2', args0: [{ type: 'field_dropdown', name: 'PROP', options: [['shape', 'shape'], ['data type', 'dtype'], ['device', 'device'], ['transpose', 'T'], ['gradient', 'grad'], ['number of dims', 'ndim'], ['element count', 'numel()']] }, { type: 'input_value', name: 'X' }], inputsInline: true, output: null, style: 'ops_blocks', tooltip: 'Reads information about a tensor.' },
    { type: 'torchy_reshape', message0: 'reshape %1 to %2', args0: [{ type: 'input_value', name: 'X' }, { type: 'field_input', name: 'SHAPE', text: '2, -1' }], inputsInline: true, output: null, style: 'ops_blocks', tooltip: 'Changes the shape. -1 means "work it out for me".' },
    { type: 'torchy_dimop', message0: '%1 %2 at dim %3', args0: [{ type: 'field_dropdown', name: 'OP', options: [['unsqueeze', 'unsqueeze'], ['squeeze', 'squeeze'], ['flatten from', 'flatten']] }, { type: 'input_value', name: 'X' }, { type: 'field_number', name: 'DIM', value: 0, precision: 1 }], inputsInline: true, output: null, style: 'ops_blocks', tooltip: 'unsqueeze adds a dimension of size 1, squeeze removes one, flatten merges dims.' },
    { type: 'torchy_index', message0: '%1 [ %2 ]', args0: [{ type: 'input_value', name: 'X' }, { type: 'field_input', name: 'IDX', text: '0' }], inputsInline: true, output: null, style: 'ops_blocks', tooltip: 'Indexing and slicing, for example 0, or :, 1, or 2:5.' },
    { type: 'torchy_cat', message0: '%1 %2 and %3 along dim %4', args0: [{ type: 'field_dropdown', name: 'OP', options: [['join', 'cat'], ['stack', 'stack']] }, { type: 'input_value', name: 'A' }, { type: 'input_value', name: 'B' }, { type: 'field_number', name: 'DIM', value: 0, precision: 1 }], inputsInline: true, output: null, style: 'ops_blocks', tooltip: 'join (torch.cat) glues along an existing dim, stack makes a new one.' },
    { type: 'torchy_convert', message0: '%1 %2', args0: [{ type: 'input_value', name: 'X' }, { type: 'field_dropdown', name: 'TO', options: [['as a Python number', '.item()'], ['as a Python list', '.tolist()'], ['as float', '.float()'], ['as integer', '.long()'], ['on the device', '.to(device)'], ['detached', '.detach()'], ['copied', '.clone()']] }], inputsInline: true, output: null, style: 'ops_blocks', tooltip: 'Converts a tensor.' },
    { type: 'torchy_backward_stmt', message0: 'compute gradients of %1', args0: [{ type: 'input_value', name: 'X' }], previousStatement: null, nextStatement: null, style: 'ops_blocks', tooltip: 'Runs backpropagation: calls .backward() on a single-number tensor.' },

    // ---- Layers (stackable)
    { type: 'layer_linear', message0: 'Linear  in %1 out %2', args0: [{ type: 'field_number', name: 'IN', value: 2, min: 1, precision: 1 }, { type: 'field_number', name: 'OUT', value: 16, min: 1, precision: 1 }], previousStatement: 'Layer', nextStatement: 'Layer', style: 'layer_blocks', tooltip: 'A fully connected layer: out = in × weights + bias.' },
    { type: 'layer_act', message0: '%1', args0: [{ type: 'field_dropdown', name: 'ACT', options: [['ReLU', 'nn.ReLU()'], ['LeakyReLU', 'nn.LeakyReLU()'], ['GELU', 'nn.GELU()'], ['SiLU', 'nn.SiLU()'], ['Tanh', 'nn.Tanh()'], ['Sigmoid', 'nn.Sigmoid()'], ['Softmax', 'nn.Softmax(dim=1)']] }], previousStatement: 'Layer', nextStatement: 'Layer', style: 'layer_blocks', tooltip: 'An activation function adds non-linearity between layers.' },
    { type: 'layer_conv2d', message0: 'Conv2d  in %1 out %2 kernel %3 padding %4', args0: [{ type: 'field_number', name: 'IN', value: 1, min: 1, precision: 1 }, { type: 'field_number', name: 'OUT', value: 16, min: 1, precision: 1 }, { type: 'field_number', name: 'K', value: 3, min: 1, precision: 1 }, { type: 'field_number', name: 'P', value: 1, min: 0, precision: 1 }], previousStatement: 'Layer', nextStatement: 'Layer', style: 'layer_blocks', tooltip: 'A 2-D convolution for images. in/out are channel counts.' },
    { type: 'layer_pool', message0: '%1 size %2', args0: [{ type: 'field_dropdown', name: 'KIND', options: [['MaxPool2d', 'MaxPool2d'], ['AvgPool2d', 'AvgPool2d']] }, { type: 'field_number', name: 'K', value: 2, min: 1, precision: 1 }], previousStatement: 'Layer', nextStatement: 'Layer', style: 'layer_blocks', tooltip: 'Shrinks an image feature map by taking the max or average of each window.' },
    { type: 'layer_flatten', message0: 'Flatten', previousStatement: 'Layer', nextStatement: 'Layer', style: 'layer_blocks', tooltip: 'Turns an image-shaped tensor into one long vector per example.' },
    { type: 'layer_dropout', message0: 'Dropout  p %1', args0: [{ type: 'field_number', name: 'P', value: 0.2, min: 0, max: 1, precision: 0.05 }], previousStatement: 'Layer', nextStatement: 'Layer', style: 'layer_blocks', tooltip: 'Randomly zeroes some values during training to reduce overfitting.' },
    { type: 'layer_norm', message0: '%1 size %2', args0: [{ type: 'field_dropdown', name: 'KIND', options: [['BatchNorm1d', 'BatchNorm1d'], ['BatchNorm2d', 'BatchNorm2d'], ['LayerNorm', 'LayerNorm']] }, { type: 'field_number', name: 'N', value: 16, min: 1, precision: 1 }], previousStatement: 'Layer', nextStatement: 'Layer', style: 'layer_blocks', tooltip: 'Normalisation layers keep activations in a healthy range.' },
    { type: 'layer_embedding', message0: 'Embedding  vocab %1 dim %2', args0: [{ type: 'field_number', name: 'V', value: 1000, min: 1, precision: 1 }, { type: 'field_number', name: 'D', value: 64, min: 1, precision: 1 }], previousStatement: 'Layer', nextStatement: 'Layer', style: 'layer_blocks', tooltip: 'Maps token ids to learned vectors.' },
    { type: 'layer_custom', message0: 'layer %1', args0: [{ type: 'field_input', name: 'CODE', text: 'nn.Identity()' }], previousStatement: 'Layer', nextStatement: 'Layer', style: 'layer_blocks', tooltip: 'Any other torch.nn layer, typed as Python.' },

    // ---- Model
    { type: 'model_sequential', message0: 'Sequential model %1 %2', args0: [{ type: 'input_dummy' }, { type: 'input_statement', name: 'LAYERS', check: 'Layer' }], output: null, style: 'model_blocks', tooltip: 'Stacks layers. Data flows through them from top to bottom.' },
    { type: 'model_class', message0: 'model class %1 %2 layers %3 forward( %4 ) %5', args0: [{ type: 'field_input', name: 'NAME', text: 'Net' }, { type: 'input_dummy' }, { type: 'input_statement', name: 'LAYERS', check: 'ModelPart' }, { type: 'field_input', name: 'ARG', text: 'x' }, { type: 'input_statement', name: 'FORWARD' }], previousStatement: null, nextStatement: null, style: 'model_blocks', tooltip: 'Defines your own nn.Module: name its layers, then describe how data flows in forward.' },
    { type: 'model_attr', message0: 'self. %1 = %2 %3', args0: [{ type: 'field_input', name: 'NAME', text: 'fc1' }, { type: 'input_dummy' }, { type: 'input_statement', name: 'LAYER', check: 'Layer' }], previousStatement: 'ModelPart', nextStatement: 'ModelPart', style: 'model_blocks', tooltip: 'Gives a layer (or a stack of layers) a name inside the model class.' },
    { type: 'fwd_apply', message0: '%1 = self. %2 ( %3 )', args0: [{ type: 'field_input', name: 'OUT', text: 'x' }, { type: 'field_input', name: 'LAYER', text: 'fc1' }, { type: 'field_input', name: 'IN', text: 'x' }], previousStatement: null, nextStatement: null, style: 'model_blocks', tooltip: 'Inside forward: passes data through one of the named layers.' },
    { type: 'fwd_act', message0: '%1 = %2 ( %3 )', args0: [{ type: 'field_input', name: 'OUT', text: 'x' }, { type: 'field_dropdown', name: 'FN', options: [['relu', 'F.relu'], ['gelu', 'F.gelu'], ['tanh', 'torch.tanh'], ['sigmoid', 'torch.sigmoid'], ['flatten', 'torch.flatten_1'], ['dropout', 'F.dropout']] }, { type: 'field_input', name: 'IN', text: 'x' }], previousStatement: null, nextStatement: null, style: 'model_blocks', tooltip: 'Inside forward: applies a function that has no weights.' },
    { type: 'fwd_add', message0: '%1 = %2 + %3', args0: [{ type: 'field_input', name: 'OUT', text: 'x' }, { type: 'field_input', name: 'A', text: 'x' }, { type: 'field_input', name: 'B', text: 'skip' }], previousStatement: null, nextStatement: null, style: 'model_blocks', tooltip: 'Inside forward: adds two tensors, for example a residual (skip) connection.' },
    { type: 'fwd_return', message0: 'return %1', args0: [{ type: 'field_input', name: 'X', text: 'x' }], previousStatement: null, style: 'model_blocks', tooltip: 'Inside forward: the model’s output.' },
    { type: 'model_new', message0: 'new %1 model', args0: [{ type: 'field_input', name: 'NAME', text: 'Net' }], output: null, style: 'model_blocks', tooltip: 'Creates a model from a model class.' },
    { type: 'model_call', message0: 'run %1 on %2', args0: [{ type: 'field_variable', name: 'MODEL', variable: 'model' }, { type: 'input_value', name: 'X' }], inputsInline: true, output: null, style: 'model_blocks', tooltip: 'Passes input through the model and gives its output (a prediction).' },
    { type: 'model_mode', message0: 'put %1 in %2 mode', args0: [{ type: 'field_variable', name: 'MODEL', variable: 'model' }, { type: 'field_dropdown', name: 'MODE', options: [['training', 'train'], ['evaluation', 'eval']] }], previousStatement: null, nextStatement: null, style: 'model_blocks', tooltip: 'Dropout and BatchNorm behave differently when training and evaluating.' },
    { type: 'model_to_device', message0: 'move %1 to the device', args0: [{ type: 'field_variable', name: 'MODEL', variable: 'model' }], previousStatement: null, nextStatement: null, style: 'model_blocks', tooltip: 'Moves the model’s weights to the GPU (or CPU).' },
    { type: 'model_params', message0: 'number of weights in %1', args0: [{ type: 'field_variable', name: 'MODEL', variable: 'model' }], output: null, style: 'model_blocks', tooltip: 'Counts every learnable number in the model.' },
    { type: 'model_save', message0: 'save %1 weights to file %2', args0: [{ type: 'field_variable', name: 'MODEL', variable: 'model' }, { type: 'field_input', name: 'FILE', text: 'model.pt' }], previousStatement: null, nextStatement: null, style: 'model_blocks', tooltip: 'Writes the model’s weights (state_dict) to a file.' },
    { type: 'model_load', message0: 'load weights into %1 from file %2', args0: [{ type: 'field_variable', name: 'MODEL', variable: 'model' }, { type: 'field_input', name: 'FILE', text: 'model.pt' }], previousStatement: null, nextStatement: null, style: 'model_blocks', tooltip: 'Reads weights saved earlier into a model with the same layers.' },

    // ---- Data
    { type: 'data_toy', message0: 'make %1 data, %2 samples, into %3 and %4', args0: [{ type: 'field_dropdown', name: 'KIND', options: [['straight line (regression)', 'line'], ['XOR (2 classes)', 'xor'], ['circles (2 classes)', 'circles'], ['spiral (3 classes)', 'spiral']] }, { type: 'field_number', name: 'N', value: 300, min: 10, precision: 1 }, { type: 'field_variable', name: 'X', variable: 'X' }, { type: 'field_variable', name: 'Y', variable: 'y' }], previousStatement: null, nextStatement: null, style: 'data_blocks', tooltip: 'Generates a small practice dataset: inputs go in the first variable, answers in the second.' },
    { type: 'data_split', message0: 'split %1 %2 keeping %3 % for testing', args0: [{ type: 'field_variable', name: 'X', variable: 'X' }, { type: 'field_variable', name: 'Y', variable: 'y' }, { type: 'field_number', name: 'PCT', value: 20, min: 1, max: 90, precision: 1 }], previousStatement: null, nextStatement: null, style: 'data_blocks', tooltip: 'Shuffles and splits into X_train, y_train, X_test and y_test.' },
    { type: 'data_loader', message0: 'batches of %1 and %2 size %3 shuffle %4', args0: [{ type: 'input_value', name: 'X' }, { type: 'input_value', name: 'Y' }, { type: 'field_number', name: 'BS', value: 32, min: 1, precision: 1 }, { type: 'field_checkbox', name: 'SHUF', checked: true }], inputsInline: true, output: null, style: 'data_blocks', tooltip: 'A DataLoader that serves (inputs, answers) in mini-batches.' },
    { type: 'data_vision', message0: 'load %1 images into %2 (train) and %3 (test) batch %4', args0: [{ type: 'field_dropdown', name: 'DS', options: [['MNIST digits', 'MNIST'], ['Fashion-MNIST', 'FashionMNIST'], ['CIFAR-10', 'CIFAR10']] }, { type: 'field_variable', name: 'TRAIN', variable: 'train_loader' }, { type: 'field_variable', name: 'TEST', variable: 'test_loader' }, { type: 'field_number', name: 'BS', value: 64, min: 1, precision: 1 }], previousStatement: null, nextStatement: null, style: 'data_blocks', tooltip: 'Downloads a classic image dataset with torchvision and wraps it in DataLoaders.' },
    { type: 'data_for_batch', message0: 'for each batch %1 , %2 in %3 %4 %5', args0: [{ type: 'field_variable', name: 'XB', variable: 'xb' }, { type: 'field_variable', name: 'YB', variable: 'yb' }, { type: 'input_value', name: 'LOADER' }, { type: 'input_dummy' }, { type: 'input_statement', name: 'DO' }], inputsInline: true, previousStatement: null, nextStatement: null, style: 'data_blocks', tooltip: 'Repeats the blocks inside once for every mini-batch.' },
    { type: 'data_len', message0: 'size of %1', args0: [{ type: 'input_value', name: 'X' }], output: null, style: 'data_blocks', tooltip: 'len(): number of examples (or rows).' },

    // ---- Training
    { type: 'train_loss', message0: '%1 loss', args0: [{ type: 'field_dropdown', name: 'KIND', options: [['mean squared error', 'MSELoss'], ['cross entropy', 'CrossEntropyLoss'], ['binary cross entropy', 'BCEWithLogitsLoss'], ['mean absolute error', 'L1Loss'], ['Huber', 'HuberLoss']] }], output: null, style: 'train_blocks', tooltip: 'Measures how wrong the predictions are. MSE for numbers, cross entropy for classes.' },
    { type: 'train_optim', message0: '%1 optimizer for %2 learning rate %3', args0: [{ type: 'field_dropdown', name: 'KIND', options: [['Adam', 'Adam'], ['SGD', 'SGD'], ['AdamW', 'AdamW'], ['RMSprop', 'RMSprop']] }, { type: 'field_variable', name: 'MODEL', variable: 'model' }, { type: 'field_number', name: 'LR', value: 0.01, min: 0, precision: 0.0001 }], output: null, style: 'train_blocks', tooltip: 'Updates the model’s weights using the gradients.' },
    { type: 'train_fit', message0: 'train %1 for %2 epochs %3 on batches %4 %5 loss %6 optimizer %7 %8 print every %9 epochs', args0: [{ type: 'field_variable', name: 'MODEL', variable: 'model' }, { type: 'field_number', name: 'EPOCHS', value: 50, min: 1, precision: 1 }, { type: 'input_dummy' }, { type: 'field_variable', name: 'LOADER', variable: 'loader' }, { type: 'input_dummy' }, { type: 'field_variable', name: 'LOSS', variable: 'loss_fn' }, { type: 'field_variable', name: 'OPT', variable: 'optimizer' }, { type: 'input_dummy' }, { type: 'field_number', name: 'EVERY', value: 10, min: 1, precision: 1 }], previousStatement: null, nextStatement: null, style: 'train_blocks', tooltip: 'The whole training loop in one block. Losses are kept in a list called history.' },
    { type: 'train_zero', message0: 'clear old gradients in %1', args0: [{ type: 'field_variable', name: 'OPT', variable: 'optimizer' }], previousStatement: null, nextStatement: null, style: 'train_blocks', tooltip: 'optimizer.zero_grad(): gradients add up unless you clear them each step.' },
    { type: 'train_compute_loss', message0: 'set %1 to %2 of %3 vs %4', args0: [{ type: 'field_variable', name: 'VAR', variable: 'loss' }, { type: 'field_variable', name: 'FN', variable: 'loss_fn' }, { type: 'input_value', name: 'PRED' }, { type: 'input_value', name: 'TARGET' }], inputsInline: true, previousStatement: null, nextStatement: null, style: 'train_blocks', tooltip: 'Compares predictions with the right answers.' },
    { type: 'train_backward', message0: 'backpropagate %1', args0: [{ type: 'field_variable', name: 'VAR', variable: 'loss' }], previousStatement: null, nextStatement: null, style: 'train_blocks', tooltip: 'loss.backward(): works out how each weight affected the loss.' },
    { type: 'train_step', message0: 'update weights with %1', args0: [{ type: 'field_variable', name: 'OPT', variable: 'optimizer' }], previousStatement: null, nextStatement: null, style: 'train_blocks', tooltip: 'optimizer.step(): nudges every weight to lower the loss.' },
    { type: 'train_nograd', message0: 'without tracking gradients %1 %2', args0: [{ type: 'input_dummy' }, { type: 'input_statement', name: 'DO' }], previousStatement: null, nextStatement: null, style: 'train_blocks', tooltip: 'with torch.no_grad(): faster and lighter when you only want predictions.' },
    { type: 'train_accuracy', message0: 'accuracy of %1 vs %2', args0: [{ type: 'input_value', name: 'PRED' }, { type: 'input_value', name: 'TARGET' }], inputsInline: true, output: null, style: 'train_blocks', tooltip: 'Fraction of examples where the highest score is the right class.' },
    { type: 'train_evaluate', message0: 'test %1 on batches %2 and print accuracy', args0: [{ type: 'field_variable', name: 'MODEL', variable: 'model' }, { type: 'field_variable', name: 'LOADER', variable: 'test_loader' }], previousStatement: null, nextStatement: null, style: 'train_blocks', tooltip: 'Runs the model over a whole DataLoader and prints how often it was right.' },
    { type: 'train_log', message0: 'print epoch %1 and loss %2', args0: [{ type: 'field_variable', name: 'EPOCH', variable: 'epoch' }, { type: 'field_variable', name: 'LOSS', variable: 'loss' }], previousStatement: null, nextStatement: null, style: 'train_blocks', tooltip: 'Prints a progress line.' },
    { type: 'train_plot', message0: 'plot %1 as a chart titled %2', args0: [{ type: 'field_variable', name: 'LIST', variable: 'history' }, { type: 'field_input', name: 'TITLE', text: 'Training loss' }], previousStatement: null, nextStatement: null, style: 'train_blocks', tooltip: 'Draws a line chart with matplotlib.' },

    // ---- Python escape hatches
    { type: 'py_stmt', message0: 'python %1', args0: [{ type: 'field_input', name: 'CODE', text: 'print("hello")' }], previousStatement: null, nextStatement: null, style: 'python_blocks', tooltip: 'Any line of Python you want to type yourself.' },
    { type: 'py_expr', message0: 'python %1', args0: [{ type: 'field_input', name: 'CODE', text: 'x * 2' }], output: null, style: 'python_blocks', tooltip: 'Any Python expression you want to type yourself.' },
  ];
  Blockly.common.defineBlocksWithJsonArray(DEFS);

  // -------------------------------------------------------------- generators
  const F = g.forBlock;

  F.torchy_seed = (b, gen) => { need(gen, 'torch'); return `torch.manual_seed(${num(b, 'N')})\n`; };
  F.torchy_device = (b, gen) => { need(gen, 'torch'); return 'device = torch.device("cuda" if torch.cuda.is_available() else "cpu")\nprint("Using device:", device)\n'; };
  F.torchy_device_get = (b, gen) => { need(gen, 'torch'); return ['device', O.ATOMIC]; };
  F.torchy_print = (b, gen) => {
    const label = txt(b, 'LABEL');
    const value = gen.valueToCode(b, 'VALUE', O.NONE);
    const parts = [];
    if (label) parts.push(pyStr(label));
    if (value) parts.push(value);
    return `print(${parts.join(', ')})\n`;
  };
  F.torchy_comment = (b) => `# ${txt(b, 'TEXT')}\n`;

  F.torchy_tensor = (b, gen) => {
    need(gen, 'torch');
    let data = txt(b, 'DATA') || '0';
    if (!/^\[.*\]$/.test(data) || data.includes('],')) data = `[${data}]`;
    const dt = b.getFieldValue('DTYPE');
    return [`torch.tensor(${data}${dt === 'AUTO' ? '' : ', dtype=' + dt})`, O.FUNCTION_CALL];
  };
  F.torchy_create = (b, gen) => { need(gen, 'torch'); return [`torch.${b.getFieldValue('KIND')}(${shape(txt(b, 'SHAPE'))})`, O.FUNCTION_CALL]; };
  F.torchy_randint = (b, gen) => {
    need(gen, 'torch');
    const s = shape(txt(b, 'SHAPE'));
    return [`torch.randint(${num(b, 'LOW')}, ${num(b, 'HIGH')}, (${s}${s.includes(',') ? '' : ','}))`, O.FUNCTION_CALL];
  };
  F.torchy_arange = (b, gen) => { need(gen, 'torch'); const st = num(b, 'STEP'); return [`torch.arange(${num(b, 'START')}, ${num(b, 'END')}${st === '1' ? '' : ', ' + st})`, O.FUNCTION_CALL]; };
  F.torchy_linspace = (b, gen) => { need(gen, 'torch'); return [`torch.linspace(${num(b, 'START')}, ${num(b, 'END')}, ${num(b, 'N')})`, O.FUNCTION_CALL]; };
  F.torchy_like = (b, gen) => { need(gen, 'torch'); return [`torch.${b.getFieldValue('KIND')}(${val(gen, b, 'X')})`, O.FUNCTION_CALL]; };
  F.torchy_eye = (b, gen) => { need(gen, 'torch'); return [`torch.eye(${num(b, 'N')})`, O.FUNCTION_CALL]; };
  F.torchy_from_list = (b, gen) => { need(gen, 'torch'); return [`torch.tensor(${val(gen, b, 'X', O.NONE, '[]')})`, O.FUNCTION_CALL]; };
  F.torchy_requires_grad = (b, gen) => [`${val(gen, b, 'X', O.MEMBER)}.requires_grad_()`, O.FUNCTION_CALL];

  const BINOP_ORDER = { '+': O.ADDITIVE, '-': O.ADDITIVE, '*': O.MULTIPLICATIVE, '/': O.MULTIPLICATIVE, '@': O.MULTIPLICATIVE, '**': O.EXPONENTIATION, '==': O.RELATIONAL, '>': O.RELATIONAL, '<': O.RELATIONAL };
  F.torchy_binop = (b, gen) => {
    const op = b.getFieldValue('OP');
    const ord = BINOP_ORDER[op];
    return [`${val(gen, b, 'A', ord, '0')} ${op} ${val(gen, b, 'B', ord, '0')}`, ord];
  };
  F.torchy_func = (b, gen) => { need(gen, 'torch'); return [`torch.${b.getFieldValue('FN')}(${val(gen, b, 'X')})`, O.FUNCTION_CALL]; };
  F.torchy_reduce = (b, gen) => {
    const d = b.getFieldValue('DIM');
    let code = `${val(gen, b, 'X', O.MEMBER)}.${b.getFieldValue('FN')}(${d === 'ALL' ? '' : 'dim=' + d})`;
    if (d !== 'ALL' && (b.getFieldValue('FN') === 'max' || b.getFieldValue('FN') === 'min')) code += '.values';
    return [code, O.FUNCTION_CALL];
  };
  F.torchy_softmax = (b, gen) => { need(gen, 'torch'); return [`torch.softmax(${val(gen, b, 'X')}, dim=${num(b, 'DIM')})`, O.FUNCTION_CALL]; };
  F.torchy_property = (b, gen) => [`${val(gen, b, 'X', O.MEMBER)}.${b.getFieldValue('PROP')}`, O.MEMBER];
  F.torchy_reshape = (b, gen) => [`${val(gen, b, 'X', O.MEMBER)}.reshape(${shape(txt(b, 'SHAPE'))})`, O.FUNCTION_CALL];
  F.torchy_dimop = (b, gen) => {
    const op = b.getFieldValue('OP');
    const dim = num(b, 'DIM');
    const x = val(gen, b, 'X', O.MEMBER);
    return [op === 'flatten' ? `${x}.flatten(${dim})` : `${x}.${op}(${dim})`, O.FUNCTION_CALL];
  };
  F.torchy_index = (b, gen) => [`${val(gen, b, 'X', O.MEMBER)}[${txt(b, 'IDX') || '0'}]`, O.MEMBER];
  F.torchy_cat = (b, gen) => { need(gen, 'torch'); return [`torch.${b.getFieldValue('OP')}([${val(gen, b, 'A')}, ${val(gen, b, 'B')}], dim=${num(b, 'DIM')})`, O.FUNCTION_CALL]; };
  F.torchy_convert = (b, gen) => {
    const to = b.getFieldValue('TO');
    if (to.includes('device')) need(gen, 'torch');
    return [`${val(gen, b, 'X', O.MEMBER)}${to}`, O.FUNCTION_CALL];
  };
  F.torchy_backward_stmt = (b, gen) => `${val(gen, b, 'X', O.MEMBER)}.backward()\n`;

  // Layers: each returns an expression; stacked layers become list items.
  const LAYER = {
    layer_linear: (b) => `nn.Linear(${num(b, 'IN')}, ${num(b, 'OUT')})`,
    layer_act: (b) => b.getFieldValue('ACT'),
    layer_conv2d: (b) => `nn.Conv2d(${num(b, 'IN')}, ${num(b, 'OUT')}, kernel_size=${num(b, 'K')}${num(b, 'P') === '0' ? '' : ', padding=' + num(b, 'P')})`,
    layer_pool: (b) => `nn.${b.getFieldValue('KIND')}(${num(b, 'K')})`,
    layer_flatten: () => 'nn.Flatten()',
    layer_dropout: (b) => `nn.Dropout(${num(b, 'P')})`,
    layer_norm: (b) => `nn.${b.getFieldValue('KIND')}(${num(b, 'N')})`,
    layer_embedding: (b) => `nn.Embedding(${num(b, 'V')}, ${num(b, 'D')})`,
    layer_custom: (b) => txt(b, 'CODE') || 'nn.Identity()',
  };
  function layerList(gen, first) {
    const out = [];
    for (let b = first; b; b = b.getNextBlock()) {
      if (!b.isEnabled() || !LAYER[b.type]) continue;
      out.push(LAYER[b.type](b));
    }
    need(gen, 'torch', 'nn');
    return out;
  }
  const seqCode = (items) => (items.length ? `nn.Sequential(\n${items.map((i) => g.INDENT + i + ',').join('\n')}\n)` : 'nn.Sequential()');
  for (const type of Object.keys(LAYER)) {
    F[type] = (b, gen) => {
      need(gen, 'torch', 'nn');
      // Layers only make sense inside a model block. On their own they become a comment.
      if (!b.getSurroundParent()) return `# A layer outside a model does nothing: ${LAYER[type](b)}\n`;
      return '';
    };
  }
  F.model_sequential = (b, gen) => [seqCode(layerList(gen, b.getInputTargetBlock('LAYERS'))), O.FUNCTION_CALL];
  F.model_attr = (b, gen) => {
    const items = layerList(gen, b.getInputTargetBlock('LAYER'));
    const name = ident(txt(b, 'NAME'), 'layer');
    const rhs = items.length === 1 ? items[0] : seqCode(items);
    return `self.${name} = ${rhs}\n`;
  };
  F.model_class = (b, gen) => {
    need(gen, 'torch', 'nn');
    const name = ident(txt(b, 'NAME'), 'Net');
    const arg = ident(txt(b, 'ARG'), 'x');
    const I = gen.INDENT;
    const init = gen.statementToCode(b, 'LAYERS');
    let fwd = gen.statementToCode(b, 'FORWARD');
    if (!/\breturn\b/.test(fwd)) fwd += `${I}return ${arg}\n`;
    const indent = (s) => gen.prefixLines(s, I);
    return `class ${name}(nn.Module):\n` +
      `${I}def __init__(self):\n${I}${I}super().__init__()\n` + indent(init) + '\n' +
      `${I}def forward(self, ${arg}):\n` + indent(fwd) + '\n';
  };
  F.fwd_apply = (b) => `${ident(txt(b, 'OUT'), 'x')} = self.${ident(txt(b, 'LAYER'), 'layer')}(${txt(b, 'IN') || 'x'})\n`;
  F.fwd_act = (b, gen) => {
    const fn = b.getFieldValue('FN');
    const out = ident(txt(b, 'OUT'), 'x');
    const inp = txt(b, 'IN') || 'x';
    if (fn === 'torch.flatten_1') { need(gen, 'torch'); return `${out} = torch.flatten(${inp}, 1)\n`; }
    if (fn.startsWith('F.')) need(gen, 'F');
    if (fn === 'F.dropout') return `${out} = F.dropout(${inp}, p=0.2, training=self.training)\n`;
    need(gen, 'torch');
    return `${out} = ${fn}(${inp})\n`;
  };
  F.fwd_add = (b) => `${ident(txt(b, 'OUT'), 'x')} = ${txt(b, 'A') || 'x'} + ${txt(b, 'B') || 'x'}\n`;
  F.fwd_return = (b) => `return ${txt(b, 'X') || 'x'}\n`;
  F.model_new = (b) => [`${ident(txt(b, 'NAME'), 'Net')}()`, O.FUNCTION_CALL];
  F.model_call = (b, gen) => [`${v(gen, b, 'MODEL')}(${val(gen, b, 'X')})`, O.FUNCTION_CALL];
  F.model_mode = (b, gen) => `${v(gen, b, 'MODEL')}.${b.getFieldValue('MODE')}()\n`;
  F.model_to_device = (b, gen) => `${v(gen, b, 'MODEL')} = ${v(gen, b, 'MODEL')}.to(device)\n`;
  F.model_params = (b, gen) => [`sum(p.numel() for p in ${v(gen, b, 'MODEL')}.parameters())`, O.FUNCTION_CALL];
  F.model_save = (b, gen) => { need(gen, 'torch'); return `torch.save(${v(gen, b, 'MODEL')}.state_dict(), ${pyStr(txt(b, 'FILE') || 'model.pt')})\nprint("Saved weights to", ${pyStr(txt(b, 'FILE') || 'model.pt')})\n`; };
  F.model_load = (b, gen) => { need(gen, 'torch'); return `${v(gen, b, 'MODEL')}.load_state_dict(torch.load(${pyStr(txt(b, 'FILE') || 'model.pt')}))\n`; };

  // Data
  const TOY = {
    line: ['make_line', `def make_line(n):
    """Points near the line y = 3x + 2, with a little noise."""
    X = torch.rand(n, 1) * 10
    y = 3 * X + 2 + torch.randn(n, 1)
    return X, y`],
    xor: ['make_xor', `def make_xor(n):
    """Two inputs; the class is 1 when exactly one of them is 'on'."""
    bits = torch.randint(0, 2, (n, 2)).float()
    y = (bits[:, 0] != bits[:, 1]).long()
    X = bits + 0.15 * torch.randn(n, 2)
    return X, y`],
    circles: ['make_circles', `def make_circles(n):
    """An inner ring (class 0) and an outer ring (class 1)."""
    angle = torch.rand(n) * 2 * math.pi
    y = torch.randint(0, 2, (n,))
    radius = 1.0 + y.float() + 0.15 * torch.randn(n)
    X = torch.stack([radius * torch.cos(angle), radius * torch.sin(angle)], dim=1)
    return X, y`],
    spiral: ['make_spiral', `def make_spiral(n, classes=3):
    """Three interleaved spiral arms, one class per arm."""
    per = n // classes
    xs, ys = [], []
    for c in range(classes):
        r = torch.linspace(0.05, 1.0, per)
        t = torch.linspace(c * 4.0, (c + 1) * 4.0, per) + 0.2 * torch.randn(per)
        xs.append(torch.stack([r * torch.sin(t), r * torch.cos(t)], dim=1))
        ys.append(torch.full((per,), c, dtype=torch.long))
    return torch.cat(xs), torch.cat(ys)`],
  };
  F.data_toy = (b, gen) => {
    need(gen, 'torch');
    const kind = b.getFieldValue('KIND');
    if (kind === 'circles') need(gen, 'math');
    const [fn, src] = TOY[kind];
    gen.definitions_['torchy_fn_' + fn] = src;
    return `${v(gen, b, 'X')}, ${v(gen, b, 'Y')} = ${fn}(${num(b, 'N')})\n`;
  };
  F.data_split = (b, gen) => {
    need(gen, 'torch');
    const X = v(gen, b, 'X'), y = v(gen, b, 'Y');
    return `perm = torch.randperm(len(${X}))\n` +
      `n_test = int(len(${X}) * ${num(b, 'PCT') / 100})\n` +
      `X_test, y_test = ${X}[perm[:n_test]], ${y}[perm[:n_test]]\n` +
      `X_train, y_train = ${X}[perm[n_test:]], ${y}[perm[n_test:]]\n`;
  };
  F.data_loader = (b, gen) => {
    need(gen, 'torch', 'data');
    return [`DataLoader(TensorDataset(${val(gen, b, 'X')}, ${val(gen, b, 'Y')}), batch_size=${num(b, 'BS')}, shuffle=${b.getFieldValue('SHUF') === 'TRUE' ? 'True' : 'False'})`, O.FUNCTION_CALL];
  };
  F.data_vision = (b, gen) => {
    need(gen, 'torch', 'data', 'tv');
    const ds = b.getFieldValue('DS');
    const norm = ds === 'CIFAR10' ? 'T.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5))' : 'T.Normalize((0.5,), (0.5,))';
    return `transform = T.Compose([T.ToTensor(), ${norm}])\n` +
      `train_set = torchvision.datasets.${ds}("data", train=True, download=True, transform=transform)\n` +
      `test_set = torchvision.datasets.${ds}("data", train=False, download=True, transform=transform)\n` +
      `${v(gen, b, 'TRAIN')} = DataLoader(train_set, batch_size=${num(b, 'BS')}, shuffle=True)\n` +
      `${v(gen, b, 'TEST')} = DataLoader(test_set, batch_size=${num(b, 'BS')})\n`;
  };
  F.data_for_batch = (b, gen) => {
    const body = gen.statementToCode(b, 'DO') || gen.INDENT + 'pass\n';
    return `for ${v(gen, b, 'XB')}, ${v(gen, b, 'YB')} in ${val(gen, b, 'LOADER', O.NONE, 'loader')}:\n${body}`;
  };
  F.data_len = (b, gen) => [`len(${val(gen, b, 'X')})`, O.FUNCTION_CALL];

  // Training
  F.train_loss = (b, gen) => { need(gen, 'torch', 'nn'); return [`nn.${b.getFieldValue('KIND')}()`, O.FUNCTION_CALL]; };
  F.train_optim = (b, gen) => { need(gen, 'torch', 'optim'); return [`optim.${b.getFieldValue('KIND')}(${v(gen, b, 'MODEL')}.parameters(), lr=${num(b, 'LR')})`, O.FUNCTION_CALL]; };
  F.train_fit = (b, gen) => {
    need(gen, 'torch');
    const m = v(gen, b, 'MODEL'), ld = v(gen, b, 'LOADER'), lf = v(gen, b, 'LOSS'), op = v(gen, b, 'OPT');
    const E = num(b, 'EPOCHS'), every = num(b, 'EVERY');
    const usesDevice = b.workspace.getAllBlocks(false).some((x) => x.type === 'torchy_device' && x.isEnabled());
    const mv = usesDevice ? `        xb, yb = xb.to(device), yb.to(device)\n` : '';
    return `history = []\n` +
      `for epoch in range(1, ${E} + 1):\n` +
      `    ${m}.train()\n` +
      `    total = 0.0\n` +
      `    for xb, yb in ${ld}:\n` + mv +
      `        pred = ${m}(xb)\n` +
      `        loss = ${lf}(pred, yb)\n` +
      `        ${op}.zero_grad()\n` +
      `        loss.backward()\n` +
      `        ${op}.step()\n` +
      `        total += loss.item()\n` +
      `    avg = total / len(${ld})\n` +
      `    history.append(avg)\n` +
      (every === '1' ? `    print(f"epoch {epoch:4d}  loss {avg:.4f}")\n`
        : `    if epoch % ${every} == 0 or epoch == 1:\n        print(f"epoch {epoch:4d}  loss {avg:.4f}")\n`);
  };
  F.train_zero = (b, gen) => `${v(gen, b, 'OPT')}.zero_grad()\n`;
  F.train_compute_loss = (b, gen) => `${v(gen, b, 'VAR')} = ${v(gen, b, 'FN')}(${val(gen, b, 'PRED')}, ${val(gen, b, 'TARGET')})\n`;
  F.train_backward = (b, gen) => `${v(gen, b, 'VAR')}.backward()\n`;
  F.train_step = (b, gen) => `${v(gen, b, 'OPT')}.step()\n`;
  F.train_nograd = (b, gen) => { need(gen, 'torch'); return `with torch.no_grad():\n${gen.statementToCode(b, 'DO') || gen.INDENT + 'pass\n'}`; };
  F.train_accuracy = (b, gen) => [`(${val(gen, b, 'PRED', O.MEMBER)}.argmax(dim=1) == ${val(gen, b, 'TARGET', O.RELATIONAL)}).float().mean().item()`, O.FUNCTION_CALL];
  F.train_evaluate = (b, gen) => {
    need(gen, 'torch');
    const m = v(gen, b, 'MODEL'), ld = v(gen, b, 'LOADER');
    const usesDevice = b.workspace.getAllBlocks(false).some((x) => x.type === 'torchy_device' && x.isEnabled());
    return `${m}.eval()\ncorrect, seen = 0, 0\nwith torch.no_grad():\n` +
      `    for xb, yb in ${ld}:\n` + (usesDevice ? `        xb, yb = xb.to(device), yb.to(device)\n` : '') +
      `        correct += (${m}(xb).argmax(dim=1) == yb).sum().item()\n` +
      `        seen += len(yb)\n` +
      `print(f"accuracy: {correct / seen:.1%}")\n`;
  };
  F.train_log = (b, gen) => `print(f"epoch {${v(gen, b, 'EPOCH')}}  loss {${v(gen, b, 'LOSS')}.item():.4f}")\n`;
  F.train_plot = (b, gen) => {
    need(gen, 'plt');
    return `plt.plot(${v(gen, b, 'LIST')})\nplt.title(${pyStr(txt(b, 'TITLE'))})\nplt.xlabel("epoch")\nplt.show()\n`;
  };

  F.py_stmt = (b) => `${txt(b, 'CODE')}\n`;
  F.py_expr = (b) => [txt(b, 'CODE') || 'None', O.ATOMIC];

  window.Torchy = window.Torchy || {};
  window.Torchy.generator = g;
})();
