# Torchy

Build PyTorch programs with drag-and-drop blocks. The Python updates live as you snap blocks together, built-in lessons teach tensors → models → training, and you can export a `.py` file, a Jupyter notebook (Colab-ready), or a `.torchy` project file to reopen later.

## Run it
It is a static site with no build step. Open `index.html` through any web server:

```
python -m http.server 8000     # then visit http://localhost:8000
```

## Files
- `index.html`: page layout
- `css/torchy.css`: black-and-white UI (only code highlighting uses colour)
- `js/blocks.js`: PyTorch block definitions and their Python generators
- `js/toolbox.js`: block palette and grayscale themes (light/dark)
- `js/lessons.js`: lessons and example programs
- `js/app.js`: workspace, live code, autosave, open/export
- `vendor/`: Blockly 13.5.1 (Apache-2.0) and highlight.js 11 (BSD-3)

## Block categories
Start · Tensors · Tensor ops · Layers · Model (Sequential or your own nn.Module class) · Data (toy datasets, DataLoader, MNIST/Fashion-MNIST/CIFAR-10) · Training (loss, optimizer, all-in-one train block, or a hand-built loop) · Variables · Loops & logic · Numbers & text · Functions · Python (type raw code).

Torchy generates code; it does not run PyTorch in the browser. Run the export with `pip install torch torchvision matplotlib`, or upload the notebook to Google Colab.
