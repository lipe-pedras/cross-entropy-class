"""Interactive Manim (OpenGL) explainer for cross-entropy.

Render interactively (live OpenGL window):
    source ~/.venvs/manim/bin/activate
    manim --renderer=opengl --enable_gui -p nn_scene.py FullStoryScene

Render a plain video file (cairo):
    manim -ql --renderer=cairo nn_scene.py FullStoryScene

Scenes: NetworkIntroScene, CatClassificationScene, BackpropScene,
        CrossEntropyScene, FullStoryScene (the combined narrative).

The whole file is built around ONE reusable network abstraction
(`NeuralNetworkMobject`) plus a handful of module-level animation helpers, so every
scene is just a short sequence of helper calls rather than re-coded plumbing.
Design follows 3b1b's `NetworkMobject` (_2017/nn/part1.py).
"""

import os

from manim import *

# --------------------------------------------------------------------------- #
# Shared constants
# --------------------------------------------------------------------------- #
ASSETS_DIR = os.path.join(os.path.dirname(__file__), "assets")
CAT_IMAGE = os.path.join(ASSETS_DIR, "cat.jpg")
DOG_IMAGE = os.path.join(ASSETS_DIR, "dog.jpg")

FORWARD_COLOR = YELLOW
BACKWARD_COLOR = RED


# --------------------------------------------------------------------------- #
# Reusable network abstraction
# --------------------------------------------------------------------------- #
class NeuralNetworkMobject(VGroup):
    """A neural network drawn as vertical layers of `Circle` neurons joined by
    `Line` edges. Pure VMobject, so it lives safely in a VGroup.

    Public attributes after construction:
        layers        VGroup of per-layer VGroups (the visible neuron columns).
        layer_neurons list[VGroup] of the *connectable* neuron circles per layer.
        edge_groups   VGroup with one VcGroup of lines per gap between layers.
    """

    def __init__(
        self,
        layer_sizes,
        neuron_radius=0.18,
        neuron_to_neuron_buff=MED_SMALL_BUFF,
        layer_to_layer_buff=LARGE_BUFF,
        neuron_stroke_color=BLUE,
        neuron_stroke_width=3,
        neuron_fill_color=GREEN,
        edge_color=GREY_B,
        edge_stroke_width=1.5,
        max_shown_neurons=16,
        **kwargs,
    ):
        super().__init__(**kwargs)
        self.layer_sizes = layer_sizes
        self.neuron_radius = neuron_radius
        self.neuron_to_neuron_buff = neuron_to_neuron_buff
        self.layer_to_layer_buff = layer_to_layer_buff
        self.neuron_stroke_color = neuron_stroke_color
        self.neuron_stroke_width = neuron_stroke_width
        self.neuron_fill_color = neuron_fill_color
        self.edge_color = edge_color
        self.edge_stroke_width = edge_stroke_width
        self.max_shown_neurons = max_shown_neurons

        self.layers = VGroup()
        self.layer_neurons = []
        self.edge_groups = VGroup()

        self.add_neurons()
        self.add_edges()
        # Edges first so neurons render on top of them.
        self.add(self.edge_groups, self.layers)

    # -- building blocks ---------------------------------------------------- #
    def get_layer(self, size):
        """Return (visible_group, connectable_neurons) for a layer of `size`."""
        n_shown = min(size, self.max_shown_neurons)
        neurons = VGroup(
            *[
                Circle(
                    radius=self.neuron_radius,
                    stroke_color=self.neuron_stroke_color,
                    stroke_width=self.neuron_stroke_width,
                    fill_color=self.neuron_fill_color,
                    fill_opacity=0.0,
                )
                for _ in range(n_shown)
            ]
        )
        neurons.arrange(DOWN, buff=self.neuron_to_neuron_buff)

        visible = VGroup(*neurons)
        if size > self.max_shown_neurons:
            # Decorative ellipsis to signal "more neurons here" (never connected).
            dots = MathTex(r"\vdots").move_to(neurons)
            visible.add(dots)
        return visible, neurons

    def add_neurons(self):
        for size in self.layer_sizes:
            visible, neurons = self.get_layer(size)
            self.layers.add(visible)
            self.layer_neurons.append(neurons)
        self.layers.arrange(RIGHT, buff=self.layer_to_layer_buff)

    def get_edge(self, n1, n2):
        return Line(
            n1.get_center(),
            n2.get_center(),
            buff=self.neuron_radius,
            stroke_color=self.edge_color,
            stroke_width=self.edge_stroke_width,
        )

    def add_edges(self):
        for i in range(len(self.layer_neurons) - 1):
            edge_group = VGroup()
            for n1 in self.layer_neurons[i]:
                for n2 in self.layer_neurons[i + 1]:
                    edge_group.add(self.get_edge(n1, n2))
            self.edge_groups.add(edge_group)

    # -- conveniences ------------------------------------------------------- #
    @property
    def output_neuron(self):
        return self.layer_neurons[-1][0]

    @property
    def input_layer(self):
        return self.layers[0]

    def set_output_label(self, value=0.0, color=FORWARD_COLOR, num_decimal_places=1):
        """Create a `DecimalNumber` sitting inside the single output neuron."""
        label = DecimalNumber(value, num_decimal_places=num_decimal_places, color=color)
        label.set(height=self.neuron_radius * 1.1)
        label.move_to(self.output_neuron)
        return label


# --------------------------------------------------------------------------- #
# Reusable factory + animation helpers (the anti-repetition core)
# --------------------------------------------------------------------------- #
def build_network(layer_sizes, center=True, **kwargs):
    """Thin factory returning a (centered) network."""
    network = NeuralNetworkMobject(layer_sizes, **kwargs)
    if center:
        network.move_to(ORIGIN)
    return network


def show_network(scene, network, run_time=2.0):
    """Animate the network into existence: edges grow in, then neurons pop on top."""
    scene.play(
        LaggedStart(*[GrowFromCenter(layer) for layer in network.layers], lag_ratio=0.2),
        run_time=run_time * 0.4,
    )
    scene.play(Create(network.edge_groups), run_time=run_time * 0.6)
    


def _flash_edges(scene, edge_group, color, reverse, run_time):
    pulse = edge_group.copy().set_color(color).set_stroke(width=4)
    if reverse:
        pulse.reverse_points()
    scene.play(ShowPassingFlash(pulse, time_width=0.5), run_time=run_time)


def _traverse(scene, network, direction, color, wiggle, run_time):
    """Shared layer-by-layer traversal used by both feed-forward and backprop.

    direction = +1 walks input -> output, -1 walks output -> input.
    Each layer is Indicated (and optionally Wiggled as a "punishment"); the edge
    group bridging to the next visited layer is flashed in the travel direction.
    """
    n = len(network.layer_neurons)
    order = list(range(n)) if direction == 1 else list(range(n - 1, -1, -1))
    for step, i in enumerate(order):
        scene.play(Indicate(network.layers[i], color=color), run_time=run_time)
        if wiggle:
            scene.play(Wiggle(network.layers[i]), run_time=run_time)
        if step < len(order) - 1:
            edge_index = min(i, order[step + 1])
            _flash_edges(
                scene, network.edge_groups[edge_index], color,
                reverse=(direction == -1), run_time=run_time,
            )


def feed_forward(scene, network, run_time=0.6, color=FORWARD_COLOR):
    """Animate data flowing input -> output."""
    _traverse(scene, network, direction=+1, color=color, wiggle=False, run_time=run_time)


def back_propagate(scene, network, run_time=0.6, color=BACKWARD_COLOR):
    """Animate the error flowing output -> input, wiggling each punished layer."""
    _traverse(scene, network, direction=-1, color=color, wiggle=True, run_time=run_time)


def derivative_labels(network, scale=0.6):
    """One gradient label `dL/dW_i` per weighted gap, placed below each edge group."""
    labels = VGroup()
    for i, edge_group in enumerate(network.edge_groups, start=1):
        lbl = MathTex(r"\frac{\partial L}{\partial W_%d}" % i).scale(scale)
        lbl.set_color(BACKWARD_COLOR)
        lbl.next_to(edge_group, DOWN, buff=0.15)
        labels.add(lbl)
    return labels


def cross_entropy_formulas():
    """Return (general, binary) cross-entropy MathTex, vertically stacked."""
    general = MathTex(r"H(y,\hat{y}) = -\sum_i y_i \log \hat{y}_i")
    binary = MathTex(r"L = -\big[\,y\log\hat{y} + (1-y)\log(1-\hat{y})\,\big]")
    VGroup(general, binary).arrange(DOWN, buff=0.8)
    return general, binary


# --------------------------------------------------------------------------- #
# Scenes
# --------------------------------------------------------------------------- #
class NetworkIntroScene(Scene):
    """Build a [5, 4, 4, 1] network and run a feed-forward across it."""

    def construct(self):
        title = Text("Neural Network").to_edge(UP)
        network = build_network([5, 4, 4, 1])

        self.play(Write(title))
        show_network(self, network)
        self.wait(0.3)
        feed_forward(self, network)
        self.wait(1.0)


class CatClassificationScene(Scene):
    """A trained network classifies correctly: cat -> 0.9, dog -> 0.1."""

    def construct(self):
        title = Text("Cat or not?").to_edge(UP)

        cat = ImageMobject(CAT_IMAGE)
        cat.set(height=2.4).to_edge(LEFT, buff=1.0)

        network = build_network([8, 4, 4, 1], center=False)
        network.next_to(cat, RIGHT, buff=1.5)
        Group(cat, network).move_to(0.3 * DOWN)

        arrow = Arrow(
            cat.get_right(), network.input_layer.get_left(), buff=0.2, color=GREY_B
        )

        self.play(Write(title))
        self.play(FadeIn(cat, shift=RIGHT))
        self.play(GrowArrow(arrow))
        show_network(self, network)

        # --- 1. Cat -> 0.9 (correct) -------------------------------------- #
        out = network.set_output_label(0.0)
        self.add(out)
        feed_forward(self, network)
        self.play(ChangeDecimalToValue(out, 0.9), run_time=1.2)
        self.play(Indicate(out, color=GREEN))

        cat_caption = VGroup(
            MathTex(r"\hat{y} = 0.9", color=FORWARD_COLOR),
            Text("cat — correct!", font_size=24, color=GREEN),
        ).arrange(DOWN, buff=0.2).next_to(network, DOWN, buff=0.02)
        self.play(Write(cat_caption))
        self.wait(1.0)

        # --- 2. Swap cat -> dog, feed-forward again -> 0.1 (correct) ------- #
        dog = ImageMobject(DOG_IMAGE)
        dog.set(height=2.4).move_to(cat)
        self.play(
            FadeOut(cat, shift=LEFT),
            FadeIn(dog, shift=LEFT),
            FadeOut(cat_caption),
            ChangeDecimalToValue(out, 0.0),
        )
        out.set_color(FORWARD_COLOR)
        self.wait(0.3)

        feed_forward(self, network)
        self.play(ChangeDecimalToValue(out, 0.1), run_time=1.2)
        self.play(Indicate(out, color=GREEN))

        dog_caption = VGroup(
            MathTex(r"\hat{y} = 0.1", color=FORWARD_COLOR),
            Text("not a cat — correct!", font_size=24, color=GREEN),
        ).arrange(DOWN, buff=0.2).next_to(network, DOWN, buff=0.02)
        self.play(Write(dog_caption))
        self.wait(1.0)


class BackpropScene(Scene):
    """Centralize the network and propagate the error backward."""

    def construct(self):
        title = Text("Backpropagation").to_edge(UP)

        cat = ImageMobject(CAT_IMAGE)
        cat.set(height=2.4).to_edge(LEFT, buff=1.0)
        network = build_network([6, 4, 4, 1], center=False)
        network.next_to(cat, RIGHT, buff=1.5)
        Group(cat, network).move_to(ORIGIN)
        arrow = Arrow(
            cat.get_right(), network.input_layer.get_left(), buff=0.2, color=GREY_B
        )

        self.play(Write(title))
        self.play(FadeIn(cat, shift=RIGHT), GrowArrow(arrow))
        show_network(self, network)

        # --- Feed-forward the cat to a WRONG 0.2 -------------------------- #
        out = network.set_output_label(0.0)
        self.add(out)
        feed_forward(self, network)
        self.play(ChangeDecimalToValue(out, 0.2), run_time=1.2)
        out.set_color(BACKWARD_COLOR)
        self.play(Indicate(out, color=BACKWARD_COLOR))

        caption = VGroup(
            MathTex(r"\hat{y} = 0.2", color=BACKWARD_COLOR),
            Text("should be ~1.0 — wrong!", font_size=24, color=BACKWARD_COLOR),
        ).arrange(DOWN, buff=0.2).next_to(network, DOWN, buff=0.2)
        self.play(Write(caption))
        self.wait(0.6)

        # Remove the cat and centralize the network (label rides along with it).
        self.play(
            FadeOut(cat, shift=LEFT),
            FadeOut(arrow),
            FadeOut(caption),
            Group(network, out).animate.move_to(ORIGIN),
        )
        self.wait(0.3)

        # Show the derivatives first, then let the backward pass fill them in.
        labels = derivative_labels(network)
        self.play(LaggedStart(*[Write(l) for l in labels], lag_ratio=0.3))
        self.wait(0.5)

        back_propagate(self, network)
        self.wait(1.0)


class CrossEntropyScene(Scene):
    """Erase the network and reveal the cross-entropy loss function."""

    def construct(self):
        network = build_network([5, 4, 4, 1])
        labels = derivative_labels(network)
        self.add(network, labels)
        self.wait(0.3)

        # Sweep everything away.
        self.play(
            FadeOut(network, shift=UP),
            FadeOut(labels, shift=UP),
            run_time=1.2,
        )

        title = Text("Cross-Entropy Loss").to_edge(UP)
        general, binary = cross_entropy_formulas()
        VGroup(general, binary).move_to(ORIGIN)

        self.play(Write(title))
        self.play(Write(general))
        self.wait(0.5)
        self.play(Write(binary))
        self.wait(0.3)

        note = Text("penalizes confident wrong predictions", font_size=24, color=GREY_B)
        note.next_to(binary, DOWN, buff=0.6)
        self.play(FadeIn(note, shift=UP))
        self.wait(1.0)


class FullStoryScene(Scene):
    """The combined narrative — almost entirely reused helper calls."""

    def construct(self):
        # --- 1. Cat classification + feed-forward -> 0.2 ------------------- #
        title = Text("Cross-Entropy in a Neural Network").to_edge(UP)
        cat = ImageMobject(CAT_IMAGE)
        cat.set(height=2.2).to_edge(LEFT, buff=0.8)
        network = build_network([6, 4, 4, 1], center=False)
        network.next_to(cat, RIGHT, buff=1.4)
        Group(cat, network).move_to(0.3 * DOWN)
        arrow = Arrow(
            cat.get_right(), network.input_layer.get_left(), buff=0.2, color=GREY_B
        )

        self.play(Write(title))
        self.play(FadeIn(cat, shift=RIGHT), GrowArrow(arrow))
        show_network(self, network)

        out = network.set_output_label(0.0)
        self.add(out)
        feed_forward(self, network)
        self.play(ChangeDecimalToValue(out, 0.2), run_time=1.0)
        self.play(Indicate(out, color=BACKWARD_COLOR))

        # --- 2. Plug 0.2 into the cross-entropy loss ----------------------- #
        loss = MathTex(r"L = -\log(0.2) \approx 1.61").next_to(network, DOWN, buff=0.6)
        loss.set_color(FORWARD_COLOR)
        formula = MathTex(
            r"L = -\big[\,y\log\hat{y} + (1-y)\log(1-\hat{y})\,\big]"
        ).next_to(network, DOWN, buff=0.6)
        self.play(Write(formula))
        self.wait(0.4)
        self.play(TransformMatchingShapes(formula, loss))
        self.wait(0.6)

        # --- 3. Backpropagate the error ------------------------------------ #
        self.play(
            FadeOut(cat, shift=LEFT),
            FadeOut(arrow),
            FadeOut(loss),
            Group(network, out).animate.move_to(ORIGIN),
        )
        labels = derivative_labels(network)
        self.play(LaggedStart(*[Write(l) for l in labels], lag_ratio=0.3))
        self.wait(0.5)
        back_propagate(self, network)
        self.wait(1.5)
