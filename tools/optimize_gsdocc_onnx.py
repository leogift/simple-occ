#!/usr/bin/env python3
#---------------------------------------------------------------------------------------#
# ONNX graph slimming for the GSDOCC edge-NPU export.                                   #
#---------------------------------------------------------------------------------------#
"""Remove Identity nodes, prune orphan Constant nodes, and freeze static shapes.

What this does
--------------
The public GSDOCC ONNX export (once the CUDA ``bev_pool_v2`` / 3D-conv blockers
are removed) carries dozens of no-op ``Identity`` forwarders and dead
``Constant`` nodes, and leaves intermediate feature shapes un-annotated. On an
edge-NPU compiler that means wasted graph-parse time and, worse, dynamic-shape
uncertainty that some toolchains reject outright.

This script is a *post-export* pass, run on the already-adapted graph:

1. **Identity elimination** -- rewire every consumer of an ``Identity`` output
   directly to its input (following chains), then drop the ``Identity`` nodes.
2. **Orphan Constant pruning** -- drop ``Constant`` nodes whose output is no
   longer referenced by any node input or graph output.
3. **Strict static-shape inference** -- run ``infer_shapes(strict_mode=True)``
   and report how many ``value_info`` entries are static / dynamic / unranked.

The strict-shape step is a *gate*, not a cosmetic report: if it fails (for
example because a custom op is still in the graph), the script still writes the
slimmed model but exits non-zero so CI cannot silently pass a dynamic graph.

Usage
-----
    python tools/optimize_gsdocc_onnx.py \
        work_dirs/full_onnx/gsdocc.onnx \
        work_dirs/full_onnx/gsdocc_optimized.onnx
"""

import argparse
import sys

import onnx
from onnx import shape_inference


def _rewire_identity_inputs(graph, ident_map):
    """Replace identity-chained input names in place, following chains."""

    def resolve(name):
        seen = set()
        while name in ident_map and name not in seen:
            seen.add(name)
            name = ident_map[name]
        return name

    for node in graph.node:
        if node.op_type == 'Identity':
            continue
        for i, inp in enumerate(node.input):
            if inp:
                node.input[i] = resolve(inp)
    for out in graph.output:
        if out.name:
            out.name = resolve(out.name)


def remove_identity(model):
    """Rewire and drop all ``Identity`` nodes. Returns the count removed."""
    graph = model.graph
    ident_map = {}
    for node in list(graph.node):
        if node.op_type == 'Identity' and node.output:
            # A well-formed Identity has exactly one input; guard anyway.
            if node.input:
                ident_map[node.output[0]] = node.input[0]
    if not ident_map:
        return 0
    _rewire_identity_inputs(graph, ident_map)
    new_nodes = [n for n in graph.node if n.op_type != 'Identity']
    removed = len(graph.node) - len(new_nodes)
    del graph.node[:]
    graph.node.extend(new_nodes)
    return removed


def prune_orphan_constants(model):
    """Drop ``Constant`` nodes whose output is never consumed. Returns count."""
    graph = model.graph
    used = set()
    for node in graph.node:
        for inp in node.input:
            if inp:
                used.add(inp)
    for out in graph.output:
        if out.name:
            used.add(out.name)

    new_nodes = []
    removed = 0
    for node in graph.node:
        if node.op_type == 'Constant':
            if node.output and node.output[0] not in used:
                removed += 1
                continue
        new_nodes.append(node)

    if removed:
        del graph.node[:]
        graph.node.extend(new_nodes)
    return removed


def constant_to_initializer(model):
    """Move tensor-valued ``Constant`` nodes into ``graph.initializer``.

    A ``Constant`` node still costs a scheduling slot and a temporary buffer in
    the compiler's memory planner; as an initializer it is plain read-only data.
    Only ``value`` (tensor) attributes are converted; scalar/list forms are left
    alone, and any output that is also a graph output is skipped (a graph output
    must be produced by a node).
    """
    import onnx
    from onnx import TensorProto

    graph = model.graph
    existing = {init.name for init in graph.initializer}
    outputs = {o.name for o in graph.output}
    kept, converted = [], 0
    for node in graph.node:
        if (node.op_type == 'Constant' and len(node.output) == 1
                and node.output[0] not in existing
                and node.output[0] not in outputs):
            value = None
            for attr in node.attribute:
                if attr.name == 'value' and \
                        attr.type == onnx.AttributeProto.TENSOR:
                    value = attr.t
            if value is not None:
                tensor = TensorProto()
                tensor.CopyFrom(value)
                tensor.name = node.output[0]
                graph.initializer.append(tensor)
                existing.add(tensor.name)
                converted += 1
                continue
        kept.append(node)
    if converted:
        del graph.node[:]
        graph.node.extend(kept)
    return converted


def count_shape_status(model):
    """Return (static, dynamic, unranked) counts over ``value_info``."""
    static = dynamic = unranked = 0
    for vi in model.graph.value_info:
        tt = vi.type.tensor_type
        if not tt.HasField('shape'):
            unranked += 1
            continue
        dims = tt.shape.dim
        if any(d.dim_param for d in dims):
            dynamic += 1
        else:
            static += 1
    return static, dynamic, unranked


def main():
    parser = argparse.ArgumentParser(
        description='GSDOCC ONNX graph slim + static shape freeze')
    parser.add_argument('input', help='input .onnx path')
    parser.add_argument('output', help='output .onnx path')
    args = parser.parse_args()

    model = onnx.load(args.input)
    total_before = len(model.graph.node)

    n_identity = remove_identity(model)
    n_const = prune_orphan_constants(model)

    onnx.checker.check_model(model)
    model = shape_inference.infer_shapes(model, strict_mode=True)
    onnx.save(model, args.output)

    total_after = len(model.graph.node)
    static, dynamic, unranked = count_shape_status(model)

    print('total nodes   : %d -> %d  (-%d, %.1f%%)'
          % (total_before, total_after, total_before - total_after,
             100.0 * (total_before - total_after) / max(total_before, 1)))
    print('Identity      : removed %d' % n_identity)
    print('Constant      : removed %d' % n_const)
    print('value_info    : static=%d dynamic=%d unranked=%d'
          % (static, dynamic, unranked))
    print('saved         : %s' % args.output)

    # Strict-shape gate: fail loud if anything is still dynamic/unranked, so a
    # caller running this in CI cannot ship a non-static graph.
    if dynamic or unranked:
        print('ERROR: strict shape inference left dynamic=%d unranked=%d '
              'entries. Resolve them before deployment.' % (dynamic, unranked),
              file=sys.stderr)
        return 1
    return 0


if __name__ == '__main__':
    sys.exit(main())


def fold_static_shape_nodes(model):
    """Replace ``Shape`` nodes whose input shape is fully known with a constant.

    Some torch ops (``flatten``, ``unflatten``, any ``reshape`` computed from
    ``.shape``) export as ``Shape -> Slice -> Concat -> Reshape`` even when every
    dimension is static. That is foldable, but the exporter does not do it, and it
    shows up as ``Shape=n`` / ``dynamic>0`` in the static-graph law -- exactly what
    the head's linear-attention block produced.

    This pass replaces such a ``Shape`` by an int64 initializer holding the dims,
    then re-runs shape inference with data propagation so the downstream
    ``Reshape``/``Slice`` outputs get concrete shapes again.

    Only touches nodes whose input shape is *provably* static; anything dynamic is
    left alone for the audit to catch.
    """
    import numpy as np
    import onnx
    from onnx import numpy_helper

    # Repeat: a replacement can unblock the shape inference of the next Shape
    # node (its input was a Reshape whose shape only becomes known after the
    # previous fold). Two or three rounds settle it; more than that means a
    # genuinely dynamic axis and the audit should see it.
    total = 0
    for _ in range(4):
        model, n = _fold_once(model)
        total += n
        if n == 0:
            break
    return model, total


def _fold_once(model):
    import numpy as np
    import onnx
    from onnx import numpy_helper

    model = onnx.shape_inference.infer_shapes(model, data_prop=True)
    static = {}
    for vi in list(model.graph.input) + list(model.graph.value_info) + \
            list(model.graph.output):
        tt = vi.type.tensor_type
        if not tt.HasField('shape'):
            continue
        dims = tt.shape.dim
        if dims and all(d.HasField('dim_value') for d in dims):
            static[vi.name] = [int(d.dim_value) for d in dims]

    used = {i.name for i in model.graph.initializer}
    replaced = 0
    keep = []
    for node in model.graph.node:
        if node.op_type == 'Shape' and node.input[0] in static:
            dims = np.asarray(static[node.input[0]], dtype=np.int64)
            name = node.output[0] + '_const'
            while name in used:
                name += '_'
            used.add(name)
            model.graph.initializer.append(
                numpy_helper.from_array(dims, name=name))
            # rewire every consumer, then drop the node
            for other in model.graph.node:
                for i, inp in enumerate(other.input):
                    if inp == node.output[0]:
                        other.input[i] = name
            replaced += 1
            continue
        keep.append(node)
    if not replaced:
        return model, 0
    del model.graph.node[:]
    model.graph.node.extend(keep)
    return model, replaced
