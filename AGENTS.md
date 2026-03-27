The goal of this project is to train a neural cellular automata to
simulate a fluid. The idea of neural cellular automata comes from this
paper:

https://distill.pub/selforg/2021/textures/

`nca.py` contains a reference implementation of a neural cellular
automata trained to grow into an image that fools the inception
computer vision model.

`stable-fluids` contains a numpy implementation of a fluid simulator
that we will use as our target.
