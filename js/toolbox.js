/* Torchy — grayscale themes and the block palette (toolbox). */
(function () {
  'use strict';
  // Dark fills carry white text, light fills carry black text (see css/torchy.css).
  const FILL = {
    setup_blocks: '#000000',
    tensor_blocks: '#3a3a3a',
    ops_blocks: '#5e5e5e',
    layer_blocks: '#1c1c1c',
    train_blocks: '#2b2b2b',
    loop_blocks: '#474747',
    logic_blocks: '#474747',
    procedure_blocks: '#474747',
    model_blocks: '#ffffff',
    data_blocks: '#e4e4e4',
    math_blocks: '#ececec',
    text_blocks: '#ececec',
    list_blocks: '#ececec',
    variable_blocks: '#f6f6f6',
    variable_dynamic_blocks: '#f6f6f6',
    python_blocks: '#f6f6f6',
    colour_blocks: '#ececec',
    hat_blocks: '#000000',
  };
  const LIGHT = new Set(['model_blocks', 'data_blocks', 'math_blocks', 'text_blocks', 'list_blocks', 'variable_blocks', 'variable_dynamic_blocks', 'python_blocks', 'colour_blocks']);

  function styles(dark) {
    const out = {};
    for (const [name, fill] of Object.entries(FILL)) {
      const light = LIGHT.has(name);
      out[name] = {
        colourPrimary: fill,
        colourSecondary: light ? '#d0d0d0' : '#8a8a8a',
        colourTertiary: dark ? (light ? '#000000' : '#8c8c8c') : '#000000',
        hat: '',
      };
    }
    return out;
  }
  const CAT = {
    setup: '#000000', tensors: '#3a3a3a', ops: '#5e5e5e', layers: '#1c1c1c', model: '#ffffff', data: '#e4e4e4',
    training: '#2b2b2b', control: '#474747', basics: '#ececec', variables: '#f6f6f6', python: '#f6f6f6',
  };
  const categoryStyles = {};
  for (const [k, c] of Object.entries(CAT)) categoryStyles[k] = { colour: c };

  const font = { family: '"Inter", "Segoe UI", system-ui, -apple-system, sans-serif', weight: '600', size: 10.5 };
  const light = Blockly.Theme.defineTheme('torchy-light', {
    base: Blockly.Themes.Classic, blockStyles: styles(false), categoryStyles, fontStyle: font, startHats: false,
    componentStyles: {
      workspaceBackgroundColour: '#fbfbfb', toolboxBackgroundColour: '#ffffff', toolboxForegroundColour: '#000000',
      flyoutBackgroundColour: '#f1f1f1', flyoutForegroundColour: '#000000', flyoutOpacity: 1,
      scrollbarColour: '#9a9a9a', scrollbarOpacity: 0.5, insertionMarkerColour: '#000000', insertionMarkerOpacity: 0.25,
      markerColour: '#000000', cursorColour: '#000000', selectedGlowColour: '#000000', replacementGlowColour: '#000000',
    },
  });
  const dark = Blockly.Theme.defineTheme('torchy-dark', {
    base: Blockly.Themes.Classic, blockStyles: styles(true), categoryStyles, fontStyle: font, startHats: false,
    componentStyles: {
      workspaceBackgroundColour: '#0d0d0d', toolboxBackgroundColour: '#000000', toolboxForegroundColour: '#ffffff',
      flyoutBackgroundColour: '#161616', flyoutForegroundColour: '#ffffff', flyoutOpacity: 1,
      scrollbarColour: '#6b6b6b', scrollbarOpacity: 0.6, insertionMarkerColour: '#ffffff', insertionMarkerOpacity: 0.3,
      markerColour: '#ffffff', cursorColour: '#ffffff', selectedGlowColour: '#ffffff', replacementGlowColour: '#ffffff',
    },
  });

  const blk = (type, extra) => Object.assign({ kind: 'block', type }, extra || {});
  const num = (n) => ({ shadow: { type: 'math_number', fields: { NUM: n } } });
  const varGet = (name) => ({ block: { type: 'variables_get', fields: { VAR: { name } } } });
  const label = (text) => ({ kind: 'label', text });

  const toolbox = {
    kind: 'categoryToolbox',
    contents: [
      { kind: 'category', name: 'Start', categorystyle: 'setup', contents: [
        label('Set up your program'),
        blk('torchy_seed'), blk('torchy_device'), blk('torchy_device_get'),
        label('See results'),
        blk('torchy_print'),
        blk('torchy_comment'),
      ] },
      { kind: 'category', name: 'Tensors', categorystyle: 'tensors', contents: [
        label('Make a tensor'),
        blk('torchy_tensor'), blk('torchy_create'), blk('torchy_randint'), blk('torchy_arange'), blk('torchy_linspace'),
        blk('torchy_eye'), blk('torchy_like'), blk('torchy_from_list'),
        label('Autograd'),
        blk('torchy_requires_grad'), blk('torchy_backward_stmt'),
      ] },
      { kind: 'category', name: 'Tensor ops', categorystyle: 'ops', contents: [
        blk('torchy_binop'), blk('torchy_func'), blk('torchy_reduce'), blk('torchy_softmax'),
        blk('torchy_property'), blk('torchy_reshape'), blk('torchy_dimop'), blk('torchy_index'), blk('torchy_cat'),
        blk('torchy_convert'),
      ] },
      { kind: 'category', name: 'Layers', categorystyle: 'layers', contents: [
        label('Stack these inside a model'),
        blk('layer_linear'), blk('layer_act'), blk('layer_dropout'), blk('layer_norm'),
        blk('layer_conv2d'), blk('layer_pool'), blk('layer_flatten'), blk('layer_embedding'), blk('layer_custom'),
      ] },
      { kind: 'category', name: 'Model', categorystyle: 'model', contents: [
        label('Quick model'),
        blk('model_sequential', { inputs: { LAYERS: { block: { type: 'layer_linear', next: { block: { type: 'layer_act', next: { block: { type: 'layer_linear', fields: { IN: 16, OUT: 1 } } } } } } } } }),
        label('Your own model class'),
        blk('model_class', { inputs: {
          LAYERS: { block: { type: 'model_attr', fields: { NAME: 'fc1' }, inputs: { LAYER: { block: { type: 'layer_linear' } } },
            next: { block: { type: 'model_attr', fields: { NAME: 'fc2' }, inputs: { LAYER: { block: { type: 'layer_linear', fields: { IN: 16, OUT: 2 } } } } } } } },
          FORWARD: { block: { type: 'fwd_apply', next: { block: { type: 'fwd_act', next: { block: { type: 'fwd_apply', fields: { LAYER: 'fc2' }, next: { block: { type: 'fwd_return' } } } } } } } },
        } }),
        blk('model_attr'), blk('fwd_apply'), blk('fwd_act'), blk('fwd_add'), blk('fwd_return'), blk('model_new'),
        label('Use a model'),
        blk('model_call'), blk('model_mode'), blk('model_params'), blk('model_to_device'), blk('model_save'), blk('model_load'),
      ] },
      { kind: 'category', name: 'Data', categorystyle: 'data', contents: [
        blk('data_toy'), blk('data_split'),
        blk('data_loader', { inputs: { X: varGet('X'), Y: varGet('y') } }),
        blk('data_vision'),
        blk('data_for_batch', { inputs: { LOADER: varGet('loader') } }),
        blk('data_len'),
      ] },
      { kind: 'category', name: 'Training', categorystyle: 'training', contents: [
        label('Ingredients'),
        blk('train_loss'), blk('train_optim'),
        label('All-in-one'),
        blk('train_fit'),
        label('Build the loop yourself'),
        blk('train_zero'), blk('train_compute_loss'), blk('train_backward'), blk('train_step'), blk('train_log'),
        label('Check how it did'),
        blk('train_nograd'), blk('train_accuracy'), blk('train_evaluate'), blk('train_plot'),
      ] },
      { kind: 'sep' },
      { kind: 'category', name: 'Variables', categorystyle: 'variables', custom: 'VARIABLE' },
      { kind: 'category', name: 'Loops & logic', categorystyle: 'control', contents: [
        blk('controls_repeat_ext', { inputs: { TIMES: num(10) } }),
        blk('controls_for', { fields: { VAR: { name: 'epoch' } }, inputs: { FROM: num(1), TO: num(10), BY: num(1) } }),
        blk('controls_forEach'), blk('controls_whileUntil'), blk('controls_flow_statements'),
        blk('controls_if'), blk('logic_compare'), blk('logic_operation'), blk('logic_negate'), blk('logic_boolean'),
      ] },
      { kind: 'category', name: 'Numbers & text', categorystyle: 'basics', contents: [
        blk('math_number'), blk('math_arithmetic', { inputs: { A: num(1), B: num(1) } }), blk('math_single'), blk('math_round'),
        blk('text'), blk('text_join'), blk('text_print'),
        blk('lists_create_with'), blk('lists_create_empty'), blk('lists_length'), blk('lists_getIndex'),
      ] },
      { kind: 'category', name: 'Functions', categorystyle: 'control', custom: 'PROCEDURE' },
      { kind: 'category', name: 'Python', categorystyle: 'python', contents: [
        label('Type your own Python'),
        blk('py_stmt'), blk('py_expr'), blk('torchy_comment'),
      ] },
    ],
  };

  window.Torchy = window.Torchy || {};
  const categoryColour = {};
  for (const c of toolbox.contents) if (c.kind === 'category') categoryColour[c.name] = CAT[c.categorystyle];
  Object.assign(window.Torchy, { toolbox, themes: { light, dark }, categoryColour });
})();
