from layer import Layer
from neuron import Neuron
from value import Value


class TestLayer:
    def test_layer_starts_with_one_neuron_per_output(self):
        """Given Layer(2, 3), expect 3 neurons, each a Neuron with 2 weights (one per input)."""
        layer = Layer(2, 3)
        assert len(layer.neurons) == 3
        for neuron in layer.neurons:
            assert len(neuron.w) == 2
            assert isinstance(neuron, Neuron)

    def test_layer_output_has_one_value_per_neuron(self):
        """Given Layer(2, 3), expect layer([1, 2]) to be a list of 3 Values."""

        layer = Layer(2, 3)
        result = layer([1, 2])
        assert len(result) == 3
        for value in result:
            assert isinstance(value, Value)

    def test_layer_parameters_are_the_parameters_of_each_neuron_in_order(self):
        """Given Layer(2, 3), expect parameters() to return 9 Values (3 neurons with 2 weights and 1 bias each): the first neuron's parameters, then the second's, then the third's (the same objects, not copies)."""
        layer = Layer(2, 3)
        parameters = layer.parameters()
        assert len(parameters) == 9
        assert parameters[0] is layer.neurons[0].w[0]
        assert parameters[1] is layer.neurons[0].w[1]
        assert parameters[2] is layer.neurons[0].b
        assert parameters[3] is layer.neurons[1].w[0]
        assert parameters[4] is layer.neurons[1].w[1]
        assert parameters[5] is layer.neurons[1].b
        assert parameters[6] is layer.neurons[2].w[0]
        assert parameters[7] is layer.neurons[2].w[1]
        assert parameters[8] is layer.neurons[2].b
