# file: model.py
# Load the original V3 inference graph without restoring legacy Python optimiser objects.

# import for type hinting
from __future__ import annotations
from collections.abc import Iterator
from typing import Any

# import libraries
from contextlib import contextmanager
from pathlib import Path


# [Function] Open the original model and expose its intermediate tensors
@contextmanager
def load_original(path: str | Path) -> Iterator[tuple[Any, dict, dict]]:
    """
    Yield a TensorFlow session, serving inputs and named inference tensors.
    """
    import tensorflow as tf
    from tensorflow.python.framework.function_def_to_graph import function_def_to_graph_def

    # V3 was saved with TensorFlow 2.4. The graph loader avoids incompatible optimiser objects.
    with tf.Graph().as_default() as graph, tf.compat.v1.Session(graph = graph) as session:
        meta = tf.compat.v1.saved_model.loader.load(session, ['serve'], str(path))
        signature = meta.signature_def['serving_default']
        inputs = {name: graph.get_tensor_by_name(value.name) for name, value in signature.inputs.items()}
        functions = {function.signature.name: function for function in meta.graph_def.library.function}
        call = graph.get_tensor_by_name(signature.outputs['cls'].name).op
        function = functions[call.get_attr('f').name]
        arguments = list(call.inputs)

        # Unwrap the serving signature; import the unchanged model body to expose layer_norm_3.
        bindings = dict(zip((argument.name for argument in function.signature.input_arg), arguments))
        calls = [node for node in function.node_def if node.op == 'StatefulPartitionedCall']
        if len(calls) != 1:
            raise ValueError('Expected the V3 serving wrapper with one model call.')
        call = calls[0]
        arguments = [bindings[name] for name in call.input if not name.startswith('^')]
        function = functions[call.attr['f'].func.name]
        definition, _ = function_def_to_graph_def(function)
        tf.import_graph_def(definition, name = 'probe', input_map = {
            argument.name + ':0': value for argument, value in zip(function.signature.input_arg, arguments)})
        tensors = {node.name.removeprefix('mag_model/'): graph.get_tensor_by_name('probe/' + node.name + ':0')
                   for node in function.node_def if node.op != 'NoOp'}
        tensors['serving_cls'] = graph.get_tensor_by_name(signature.outputs['cls'].name)
        yield session, inputs, tensors
