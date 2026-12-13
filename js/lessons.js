/* Torchy — built-in lessons and their example programs. */
(function () {
  'use strict';
  // Tiny builders for Blockly's JSON format.
  const B = (type, fields, inputs) => {
    const b = { type };
    if (fields) b.fields = fields;
    if (inputs) b.inputs = {};
    if (inputs) for (const [k, blk] of Object.entries(inputs)) b.inputs[k] = Array.isArray(blk) ? { block: chain(...blk) } : { block: blk };
    return b;
  };
  function chain(...blocks) {
    for (let i = 0; i < blocks.length - 1; i++) blocks[i].next = { block: blocks[i + 1] };
    return blocks[0];
  }
  const V = (name) => ({ name });
  const get = (name) => B('variables_get', { VAR: V(name) });
  const set = (name, value) => B('variables_set', { VAR: V(name) }, { VALUE: value });
  const print = (label, value) => B('torchy_print', { LABEL: label }, value ? { VALUE: value } : null);
  const num = (n) => B('math_number', { NUM: n });
  const tensor = (data) => B('torchy_tensor', { DATA: data, DTYPE: 'AUTO' });
  const create = (kind, shape) => B('torchy_create', { KIND: kind, SHAPE: shape });
  const prop = (p, x) => B('torchy_property', { PROP: p }, { X: x });
  const linear = (i, o) => B('layer_linear', { IN: i, OUT: o });
  const act = (a) => B('layer_act', { ACT: a || 'nn.ReLU()' });
  const seq = (...layers) => B('model_sequential', null, { LAYERS: layers });
  const call = (model, x) => B('model_call', { MODEL: V(model) }, { X: x });
  const program = (...stack) => ({ blocks: { languageVersion: 0, blocks: [Object.assign(chain(...stack), { x: 40, y: 40 })] } });

  const examples = {
    hello: () => program(
      B('torchy_comment', { TEXT: 'Your first tensors' }),
      set('a', tensor('1, 2, 3')),
      print('a =', get('a')),
      set('b', create('ones', '2, 3')),
      print('b =', get('b')),
      print('shape of b:', prop('shape', get('b'))),
    ),
    math: () => program(
      B('torchy_seed', { N: 0 }),
      set('x', create('randn', '3, 2')),
      set('w', create('randn', '2, 4')),
      set('y', B('torchy_binop', { OP: '@' }, { A: get('x'), B: get('w') })),
      print('x @ w has shape', prop('shape', get('y'))),
      print('average of y:', B('torchy_convert', { TO: '.item()' }, { X: B('torchy_reduce', { FN: 'mean', DIM: 'ALL' }, { X: get('y') }) })),
      print('relu(y) =', B('torchy_func', { FN: 'relu' }, { X: get('y') })),
      print('row sums:', B('torchy_reduce', { FN: 'sum', DIM: '1' }, { X: get('y') })),
    ),
    autograd: () => program(
      set('x', B('torchy_requires_grad', null, { X: tensor('2.0, 3.0') })),
      set('y', B('torchy_reduce', { FN: 'sum', DIM: 'ALL' }, { X: B('torchy_binop', { OP: '**' }, { A: get('x'), B: num(2) }) })),
      print('y =', get('y')),
      B('torchy_backward_stmt', null, { X: get('y') }),
      print('dy/dx (should be 2x):', prop('grad', get('x'))),
    ),
    model: () => program(
      B('torchy_seed', { N: 0 }),
      set('model', seq(linear(4, 16), act(), linear(16, 3))),
      print('', get('model')),
      print('learnable weights:', B('model_params', { MODEL: V('model') })),
      set('x', create('randn', '5, 4')),
      set('out', call('model', get('x'))),
      print('output shape:', prop('shape', get('out'))),
    ),
    regression: () => program(
      B('torchy_seed', { N: 0 }),
      B('data_toy', { KIND: 'line', N: 200, X: V('X'), Y: V('y') }),
      set('model', seq(linear(1, 16), act(), linear(16, 1))),
      set('loader', B('data_loader', { BS: 32, SHUF: true }, { X: get('X'), Y: get('y') })),
      set('loss_fn', B('train_loss', { KIND: 'MSELoss' })),
      set('optimizer', B('train_optim', { KIND: 'Adam', MODEL: V('model'), LR: 0.01 })),
      B('train_fit', { MODEL: V('model'), EPOCHS: 100, LOADER: V('loader'), LOSS: V('loss_fn'), OPT: V('optimizer'), EVERY: 20 }),
      print('model(4) — should be close to 14:', B('torchy_convert', { TO: '.item()' }, { X: call('model', tensor('4.0')) })),
      B('train_plot', { LIST: V('history'), TITLE: 'Training loss' }),
    ),
    spiral: () => program(
      B('torchy_seed', { N: 0 }),
      B('model_class', { NAME: 'SpiralNet', ARG: 'x' }, {
        LAYERS: [
          B('model_attr', { NAME: 'fc1' }, { LAYER: linear(2, 64) }),
          B('model_attr', { NAME: 'fc2' }, { LAYER: linear(64, 64) }),
          B('model_attr', { NAME: 'out' }, { LAYER: linear(64, 3) }),
        ],
        FORWARD: [
          B('fwd_apply', { OUT: 'x', LAYER: 'fc1', IN: 'x' }),
          B('fwd_act', { OUT: 'x', FN: 'F.relu', IN: 'x' }),
          B('fwd_apply', { OUT: 'x', LAYER: 'fc2', IN: 'x' }),
          B('fwd_act', { OUT: 'x', FN: 'F.relu', IN: 'x' }),
          B('fwd_apply', { OUT: 'x', LAYER: 'out', IN: 'x' }),
          B('fwd_return', { X: 'x' }),
        ],
      }),
      B('data_toy', { KIND: 'spiral', N: 600, X: V('X'), Y: V('y') }),
      B('data_split', { X: V('X'), Y: V('y'), PCT: 20 }),
      set('model', B('model_new', { NAME: 'SpiralNet' })),
      set('loader', B('data_loader', { BS: 32, SHUF: true }, { X: get('X_train'), Y: get('y_train') })),
      set('loss_fn', B('train_loss', { KIND: 'CrossEntropyLoss' })),
      set('optimizer', B('train_optim', { KIND: 'Adam', MODEL: V('model'), LR: 0.005 })),
      B('controls_for', { VAR: V('epoch') }, {
        FROM: num(1), TO: num(100), BY: num(1),
        DO: [
          B('data_for_batch', { XB: V('xb'), YB: V('yb') }, {
            LOADER: get('loader'),
            DO: [
              set('pred', call('model', get('xb'))),
              B('train_compute_loss', { VAR: V('loss'), FN: V('loss_fn') }, { PRED: get('pred'), TARGET: get('yb') }),
              B('train_zero', { OPT: V('optimizer') }),
              B('train_backward', { VAR: V('loss') }),
              B('train_step', { OPT: V('optimizer') }),
            ],
          }),
          B('controls_if', null, {
            IF0: B('logic_compare', { OP: 'EQ' }, { A: B('math_modulo', null, { DIVIDEND: get('epoch'), DIVISOR: num(20) }), B: num(0) }),
            DO0: B('train_log', { EPOCH: V('epoch'), LOSS: V('loss') }),
          }),
        ],
      }),
      B('train_nograd', null, {
        DO: print('test accuracy:', B('train_accuracy', null, { PRED: call('model', get('X_test')), TARGET: get('y_test') })),
      }),
    ),
    mnist: () => program(
      B('torchy_seed', { N: 0 }),
      B('torchy_device'),
      B('data_vision', { DS: 'MNIST', TRAIN: V('train_loader'), TEST: V('test_loader'), BS: 64 }),
      set('model', seq(
        B('layer_conv2d', { IN: 1, OUT: 16, K: 3, P: 1 }), act(), B('layer_pool', { KIND: 'MaxPool2d', K: 2 }),
        B('layer_conv2d', { IN: 16, OUT: 32, K: 3, P: 1 }), act(), B('layer_pool', { KIND: 'MaxPool2d', K: 2 }),
        B('layer_flatten'), linear(1568, 128), act(), linear(128, 10),
      )),
      B('model_to_device', { MODEL: V('model') }),
      set('loss_fn', B('train_loss', { KIND: 'CrossEntropyLoss' })),
      set('optimizer', B('train_optim', { KIND: 'Adam', MODEL: V('model'), LR: 0.001 })),
      B('train_fit', { MODEL: V('model'), EPOCHS: 3, LOADER: V('train_loader'), LOSS: V('loss_fn'), OPT: V('optimizer'), EVERY: 1 }),
      B('train_evaluate', { MODEL: V('model'), LOADER: V('test_loader') }),
      B('model_save', { MODEL: V('model'), FILE: 'mnist_cnn.pt' }),
    ),
  };

  const lessons = [
    {
      id: 'welcome', title: 'Welcome to Torchy', minutes: 2,
      body: `
<p>Torchy lets you build real <b>PyTorch</b> programs by snapping blocks together. Every block is a piece of Python, and the code panel shows the program you are building as you go.</p>
<ol class="steps">
  <li>Pick a <b>category</b> on the left edge of the canvas, for example <b>Tensors</b>.</li>
  <li><b>Drag</b> a block onto the canvas. Drop it under another block until it snaps into place.</li>
  <li>Round slots take <b>values</b> (a tensor, a number, a variable). Notches stack <b>steps</b> that run from top to bottom.</li>
  <li>Watch the <b>Python</b> tab update live. Click any value field on a block to change it.</li>
  <li>When you are done, use <b>Export</b> to download a <code>.py</code> file, a Jupyter notebook, or a project file you can open again.</li>
</ol>
<h4>Block colours</h4>
<div class="legend">
  <span><i style="background:#000"></i>Start</span><span><i style="background:#3a3a3a"></i>Tensors</span><span><i style="background:#5e5e5e"></i>Tensor ops</span>
  <span><i style="background:#1c1c1c"></i>Layers</span><span><i class="lt" style="background:#fff"></i>Model</span><span><i class="lt" style="background:#e4e4e4"></i>Data</span>
  <span><i style="background:#2b2b2b"></i>Training</span><span><i style="background:#474747"></i>Loops</span><span><i class="lt" style="background:#f6f6f6"></i>Variables, Python</span>
</div>
<h4>Handy moves</h4>
<ul>
  <li>Right-click a block to duplicate it, add a comment, or read its help.</li>
  <li>Hover over a block to see what it does.</li>
  <li>Drag a block to the bin, or press <kbd>Delete</kbd>, to remove it. <kbd>Ctrl</kbd>+<kbd>Z</kbd> undoes.</li>
  <li>Your work is saved in this browser automatically.</li>
</ul>
<p class="note">Torchy writes the code; it does not run it. Run the exported file with Python and PyTorch installed, or open the notebook in Google Colab for a free GPU.</p>`,
    },
    {
      id: 'hello', title: 'Your first tensor', minutes: 3, example: 'hello',
      body: `
<p>A <b>tensor</b> is a grid of numbers: a list, a table, or a stack of tables. Everything in PyTorch, from images to model weights, is a tensor.</p>
<ol class="steps">
  <li>Open <b>Variables</b>, press <b>Create variable…</b> and name it <code>a</code>. Drag <b>set a to</b> onto the canvas.</li>
  <li>From <b>Tensors</b>, plug <b>tensor [1, 2, 3]</b> into the round slot of <b>set a to</b>.</li>
  <li>From <b>Start</b>, stack a <b>print</b> block underneath, and plug in the <b>a</b> variable.</li>
  <li>Add <b>ones with shape 2, 3</b> and print its <b>shape</b> (from <b>Tensor ops</b>).</li>
</ol>
<p>Or press <b>Load example</b> to see the finished program.</p>
<div class="try"><b>Try it:</b> change the shape to <code>4, 4, 2</code>. What does the printed shape say?</div>`,
    },
    {
      id: 'math', title: 'Tensor math', minutes: 4, example: 'math',
      body: `
<p>Tensors support everyday math, and it works on every element at once.</p>
<ul>
  <li><b>+ − × ÷</b> work element by element. Shapes must match, or one side must be a single number.</li>
  <li><b>@</b> is <b>matrix multiplication</b>: a 3×2 tensor @ a 2×4 tensor gives 3×4. The inner sizes must agree.</li>
  <li><b>sum / mean / max</b> shrink a tensor. Choose <i>overall</i> or a dimension.</li>
  <li><b>relu, sigmoid, tanh</b> are the functions neural networks use between layers.</li>
</ul>
<div class="try"><b>Try it:</b> change <code>w</code> to shape <code>3, 4</code>. The program is now wrong. Why? (Hint: inner sizes.)</div>`,
    },
    {
      id: 'autograd', title: 'Gradients (autograd)', minutes: 4, example: 'autograd',
      body: `
<p>Learning means nudging numbers to make a mistake smaller. To know which way to nudge, PyTorch computes <b>gradients</b> automatically.</p>
<ol class="steps">
  <li><b>track gradients of</b> tells PyTorch to remember every operation on <code>x</code>.</li>
  <li>We compute <code>y = sum(x²)</code>.</li>
  <li><b>compute gradients of y</b> runs <code>y.backward()</code>.</li>
  <li>Now <b>gradient of x</b> holds dy/dx, which is <code>2x</code> = [4, 6].</li>
</ol>
<div class="try"><b>Try it:</b> change the power to 3. The gradient should become <code>3x²</code>.</div>`,
    },
    {
      id: 'model', title: 'Build a neural network', minutes: 4, example: 'model',
      body: `
<p>A <b>model</b> is a stack of <b>layers</b>. The <b>Sequential model</b> block runs its layers from top to bottom.</p>
<ul>
  <li><b>Linear in 4 out 16</b> takes 4 numbers per example and produces 16.</li>
  <li><b>ReLU</b> between layers lets the network learn curves, not just straight lines.</li>
  <li>The <b>out</b> of one Linear must match the <b>in</b> of the next Linear.</li>
</ul>
<p>Use <b>run model on</b> to get predictions, and <b>number of weights</b> to see how big your model is.</p>
<div class="try"><b>Try it:</b> add a <b>Dropout</b> layer after ReLU, and a second hidden layer of 32.</div>`,
    },
    {
      id: 'regression', title: 'Train your first model', minutes: 6, example: 'regression',
      body: `
<p>Time to learn something. The data are points near the line <code>y = 3x + 2</code>, and the model has to discover that rule on its own.</p>
<ol class="steps">
  <li><b>Data:</b> <i>make straight line data</i> fills <code>X</code> (inputs) and <code>y</code> (answers).</li>
  <li><b>Batches:</b> a DataLoader serves the data in small shuffled groups.</li>
  <li><b>Loss:</b> mean squared error measures how far off the predictions are.</li>
  <li><b>Optimizer:</b> Adam updates the weights to lower the loss.</li>
  <li><b>train … for 100 epochs</b> repeats: predict → measure loss → backpropagate → update.</li>
</ol>
<p>Run the exported file: the printed loss should fall, and <code>model(4)</code> should land near 14.</p>
<div class="try"><b>Try it:</b> switch the optimizer to SGD with learning rate 0.001. Does it learn more slowly?</div>`,
    },
    {
      id: 'spiral', title: 'Your own model class and loop', minutes: 8, example: 'spiral',
      body: `
<p>Real projects define a <b>model class</b> and write the <b>training loop</b> step by step. This example classifies points on three spiral arms.</p>
<ol class="steps">
  <li><b>model class</b>: name each layer with <b>self.name =</b>, then describe the data flow in <b>forward</b>.</li>
  <li><b>split</b> keeps 20% of the data aside to test on examples the model never saw.</li>
  <li>The loop, for every batch: <b>run model</b>, <b>set loss</b>, <b>clear old gradients</b>, <b>backpropagate</b>, <b>update weights</b>.</li>
  <li><b>without tracking gradients</b> wraps the final test, which is faster and saves memory.</li>
</ol>
<p>Expect test accuracy above 90% after 100 epochs.</p>
<div class="try"><b>Try it:</b> add a skip connection: save <code>h = self.fc1(x)</code>, then use <b>x = x + h</b> before the output layer.</div>`,
    },
    {
      id: 'mnist', title: 'Recognise handwritten digits', minutes: 6, example: 'mnist',
      body: `
<p>A <b>convolutional network</b> (CNN) reads images. This one learns the MNIST digits (28×28 grey pictures of 0–9).</p>
<ul>
  <li><b>Conv2d</b> slides small filters over the image to find edges and shapes.</li>
  <li><b>MaxPool2d size 2</b> halves the width and height: 28 → 14 → 7.</li>
  <li><b>Flatten</b> turns 32 channels × 7 × 7 into 1568 numbers for the Linear layer.</li>
  <li><b>use the GPU</b> and <b>move model to the device</b> make it fast on a graphics card.</li>
</ul>
<p>This needs <code>torchvision</code>, and the first run downloads the dataset (about 12 MB). Three epochs reach about 98% accuracy.</p>
<div class="try"><b>Try it:</b> switch to Fashion-MNIST. How does the accuracy compare?</div>`,
    },
    {
      id: 'export', title: 'Export and run your project', minutes: 3,
      body: `
<p>Open <b>Export</b> in the top bar:</p>
<ul>
  <li><b>Python file (.py)</b>: run it with <code>python my_project.py</code>.</li>
  <li><b>Jupyter notebook (.ipynb)</b>: one cell per block stack. In Google Colab choose <i>File → Upload notebook</i>, then <i>Runtime → Run all</i>. Colab already has PyTorch.</li>
  <li><b>Torchy project (.torchy)</b>: your blocks, to open again later with <b>Open</b>, or to share with a friend.</li>
</ul>
<h4>Running on your own computer</h4>
<pre class="cmd">pip install torch torchvision matplotlib
python my_project.py</pre>
<p>Get the right install command for your GPU at <a href="https://pytorch.org/get-started/locally/" target="_blank" rel="noopener">pytorch.org</a>.</p>
<p class="note">Copy code copies the Python to your clipboard, so you can paste it into any editor.</p>`,
    },
  ];

  window.Torchy = window.Torchy || {};
  Object.assign(window.Torchy, { lessons, examples });
})();
