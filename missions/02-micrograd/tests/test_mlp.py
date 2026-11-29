from mlp import MLP
from value import Value


class TestMLP:
    def test_mlp_starts_with_layers_chained_by_size(self):
        """Given MLP(3, [4, 4, 1]), expect 3 layers: the first takes 3 inputs and has 4 neurons, the second takes 4 and has 4, the last takes 4 and has 1."""
        mlp = MLP(3, [4, 4, 1])
        assert len(mlp.layers) == 3
        assert len(mlp.layers[0].neurons) == 4
        assert len(mlp.layers[0].neurons[0].w) == 3
        assert len(mlp.layers[1].neurons) == 4
        assert len(mlp.layers[1].neurons[0].w) == 4
        assert len(mlp.layers[2].neurons) == 1
        assert len(mlp.layers[2].neurons[0].w) == 4

    def test_mlp_output_is_one_value_per_neuron_in_the_last_layer(self):
        """Given MLP(3, [4, 4, 1]), expect mlp([2.0, 3.0, -1.0]) to be a list with 1 Value."""
        mlp = MLP(3, [4, 4, 1])
        result = mlp([2.0, 3.0, -1.0])
        assert len(result) == 1
        assert isinstance(result[0], Value)

    def test_mlp_parameters_are_the_parameters_of_each_layer_in_order(self):
        """Given MLP(1, [2, 1]), expect parameters() to return 7 Values: the first layer's 4 (2 neurons with 1 weight and 1 bias each), then the last layer's 3 (1 neuron with 2 weights and 1 bias), the same objects, not copies."""
        mlp = MLP(1, [2, 1])
        parameters = mlp.parameters()
        assert len(parameters) == 7
        assert parameters[0] is mlp.layers[0].neurons[0].w[0]
        assert parameters[1] is mlp.layers[0].neurons[0].b
        assert parameters[2] is mlp.layers[0].neurons[1].w[0]
        assert parameters[3] is mlp.layers[0].neurons[1].b
        assert parameters[4] is mlp.layers[1].neurons[0].w[0]
        assert parameters[5] is mlp.layers[1].neurons[0].w[1]
        assert parameters[6] is mlp.layers[1].neurons[0].b
