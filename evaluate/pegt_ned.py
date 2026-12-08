"""Image2Net-style unit-cost GED/NED for PEGT drawn-only netlists.

Vertices are typed devices or NETs; multiedges are typed connected ports.
Names, positions and IDs do not constrain the minimum-edit mapping. Symmetric
passive ports are interchangeable. Chip printed numbers / observed names and
unnumbered pad roles remain distinct. Ground/terminal objects are retained,
as required by PEGT's independently reviewed physical-net protocol.

Exactness is certified by equal integer lower/upper bounds. A time-limited
MILP incumbent is an upper bound, never silently reported as exact GED.
Unresolved NED is reported as the midpoint of its certified bounds, explicitly
marked as an estimate; GED exactness and edit certificates remain unchanged.
"""
from __future__ import annotations

import hashlib
import json
import math
import re
import time
from collections import Counter, defaultdict
from pegt_evaluation_policy import normalize_text, power_body_exclusions, POWER_BODY_CATEGORIES, VERSION as POLICY_VERSION

PROTOCOL = "pegt_image2net_style_ned.v1_user_policy_20261011"
PAPER = "https://arxiv.org/html/2508.13157v2#S2.SS2"


def norm(value):
    return normalize_text(value)


def port_type(category, endpoint, prediction=False):
    category = norm(category)
    if category in ("resistor", "capacitor", "inductor", "thermistor", "mov", "motor", "crystal"):
        return category + ":port"
    if category == "chip":
        role = endpoint.get("role")
        if role in ("thermal_pad", "unnumbered_ground_pad", "die_pad"):
            return "chip:role:" + norm(role)
        if endpoint.get("name_kind") == "annotation_role":
            return "chip:unknown_port"  # do not score invented VCC/GND label text
        kind = endpoint.get("number_kind")
        number = endpoint.get("number")
        if number is not None and kind in (("upstream", "printed") if prediction else ("printed",)):
            return "chip:number:" + norm(number)
        if endpoint.get("name"):
            return "chip:name:" + norm(endpoint["name"])
        # No GT semantics may be injected into a contact-only prediction.
        return "chip:unknown_port"
    if category in ("ground", "arrow", "circle", "t-shape", "terminal_square", "external_port", "antenna"):
        return category + ":port"
    return category + ":" + norm(endpoint.get("name") or endpoint.get("number") or endpoint.get("slot") or "unknown_port")


def validate_graph(graph):
    nodes = {n["id"]: n for n in graph["nodes"]}
    if len(nodes) != len(graph["nodes"]):
        raise ValueError("duplicate graph node")
    edge_ids = set()
    for edge in graph["edges"]:
        if edge["id"] in edge_ids or edge["u"] not in nodes or edge["v"] not in nodes or edge["u"] == edge["v"]:
            raise ValueError("invalid graph edge")
        if {nodes[edge["u"]]["kind"], nodes[edge["v"]]["kind"]} != {"device", "net"}:
            raise ValueError("NED graph must connect devices to NETs")
        edge_ids.add(edge["id"])
    return nodes


def graph_counts(graph):
    return dict(devices=sum(n["kind"] == "device" for n in graph["nodes"]),
                nets=sum(n["kind"] == "net" for n in graph["nodes"]), ports=len(graph["edges"]),
                entities=len(graph["nodes"])+len(graph["edges"]))


def build_graphs(gt, debug, scoped=False, physical_mapping=None, excluded_gt=None, excluded_prediction=None):
    excluded_gt = set(excluded_gt or ()) if scoped else set()
    excluded_prediction = set(excluded_prediction or ()) if scoped else set()
    power_gt, power_prediction = power_body_exclusions(gt, debug.get("components", []))
    excluded_gt |= power_gt
    excluded_prediction |= power_prediction
    objects = {o["id"]: o for o in gt["objects"]}
    endpoints = {e["id"]: e for e in gt["endpoints"]}
    by_object = defaultdict(list)
    for e in endpoints.values():
        by_object[e["object_id"]].append(e["id"])
    # A completely deferred object disappears on both sides of the scoped graph.
    for oid, eids in by_object.items():
        if set(eids) <= excluded_gt:
            cid = objects[oid].get("source_ref", {}).get("frozen_component_id")
            if cid:
                excluded_prediction.add(cid)
    active_objects = {oid for oid in objects if norm(objects[oid]["category"]) not in POWER_BODY_CATEGORIES and not (by_object[oid] and set(by_object[oid]) <= excluded_gt)}
    g = dict(nodes=[], edges=[])
    for oid in sorted(active_objects):
        obj = objects[oid]
        g["nodes"].append(dict(id="D:"+oid, kind="device", type=norm(obj["category"]),
                               prediction_ref=obj.get("source_ref", {}).get("frozen_component_id")))
    for net in gt["nets"]:
        members = [eid for eid in net["members"] if eid not in excluded_gt]
        if not members:
            continue
        nid = "N:"+net["id"]
        g["nodes"].append(dict(id=nid, kind="net", type="NET"))
        for eid in members:
            endpoint = endpoints[eid]
            g["edges"].append(dict(id=eid, u="D:"+endpoint["object_id"], v=nid,
                                   type=port_type(objects[endpoint["object_id"]]["category"], endpoint)))
    p = dict(nodes=[], edges=[])
    components = {c["id"]: c for c in debug.get("components", []) if c["id"] not in excluded_prediction}
    for cid, comp in components.items():
        p["nodes"].append(dict(id="D:"+cid, kind="device", type=norm(comp["category"])))
    pins = {pin["id"]: (cid, pin) for cid, comp in components.items() for pin in comp.get("pins", [])}
    external = {x["terminal_id"]: x for x in debug.get("external_ports", []) if x.get("kind") in ("ground_reference", "closed_external_port")}
    # The anonymous inline markers are wire decoration, not new devices.
    external_types = {"ground_reference": "ground", "closed_external_port": "terminal_square"}
    physical_mapping = physical_mapping or {}
    excluded_keys = {k for k, eid in physical_mapping.items() if eid in excluded_gt}
    seen_contacts = set()
    for net in debug.get("physical_nets", []):
        edges = []
        for member in net.get("members", []):
            cid, pid, tid = member.get("component_id"), member.get("pin_id"), member.get("terminal_id")
            if cid in excluded_prediction or ("pin", pid) in excluded_keys or ("terminal", tid) in excluded_keys:
                continue
            comp = components.get(cid)
            pin = pins.get(pid, (None, None))[1]
            if comp:
                if not pin:
                    # Assigned contacts with missing semantic pin must survive.
                    pin = dict(number_kind="unknown")
                edge_id = pid or ("contact:"+str(cid)+":"+str(tid))
                label = port_type(comp["category"], pin, prediction=True)
                owner = "D:"+cid
            elif tid in external:
                ext = external[tid]
                owner = "D:"+ext["id"]
                category = external_types[ext["kind"]]
                edge_id = ext["id"]
                label = port_type(category, {})
                if not any(n["id"] == owner for n in p["nodes"]):
                    p["nodes"].append(dict(id=owner, kind="device", type=norm(category)))
            else:
                continue  # Unassigned free tips have no independently complete B GT.
            # Parallel device ports are retained; duplicate references to one
            # actual pin in the same net are serialization duplicates.
            key = (net["id"], owner, edge_id)
            if key in seen_contacts:
                continue
            seen_contacts.add(key)
            edges.append(dict(id=f"{net['id']}:{edge_id}", u=owner, v="N:"+net["id"], type=label))
        if edges:
            p["nodes"].append(dict(id="N:"+net["id"], kind="net", type="NET"))
            p["edges"].extend(edges)
    validate_graph(g)
    validate_graph(p)
    return g, p


def mapping_cost(g, p, mapping, include_operations=False):
    gn, pn = validate_graph(g), validate_graph(p)
    if any(k not in gn or v not in pn for k, v in mapping.items()) or len(set(mapping.values())) != len(mapping):
        raise ValueError("invalid node edit mapping")
    deleted = [n for n in gn if n not in mapping]
    inserted = [n for n in pn if n not in set(mapping.values())]
    substituted = [(u, v) for u, v in mapping.items() if gn[u]["type"] != pn[v]["type"]]
    groups_g, groups_p = defaultdict(Counter), defaultdict(Counter)
    edge_deleted = 0
    for e in g["edges"]:
        if e["u"] not in mapping or e["v"] not in mapping:
            edge_deleted += 1
        else:
            groups_g[tuple(sorted((mapping[e["u"]], mapping[e["v"]])))][e["type"]] += 1
    for e in p["edges"]:
        groups_p[tuple(sorted((e["u"], e["v"])))][e["type"]] += 1
    edge_inserted, edge_substituted, equal_edges = 0, 0, 0
    for pair in groups_g.keys() | groups_p.keys():
        a, b = groups_g[pair], groups_p[pair]
        same = sum((a & b).values())
        na, nb = sum(a.values()), sum(b.values())
        equal_edges += same
        edge_substituted += min(na, nb)-same
        edge_deleted += max(0, na-nb)
        edge_inserted += max(0, nb-na)
    operations = dict(node_delete=len(deleted), node_insert=len(inserted), node_substitute=len(substituted),
                      edge_delete=edge_deleted, edge_insert=edge_inserted, edge_substitute=edge_substituted)
    cost = sum(operations.values())
    if include_operations:
        return cost, dict(counts=operations, deleted_node_ids=deleted, inserted_node_ids=inserted,
                          substituted_nodes=[dict(gt=u, prediction=v, gt_type=gn[u]["type"], prediction_type=pn[v]["type"]) for u, v in substituted],
                          node_mapping=mapping, unchanged_port_edges=equal_edges)
    return cost


def histogram_lower_bound(g, p):
    total = 0
    for field in ("nodes", "edges"):
        a, b = Counter(v["type"] for v in g[field]), Counter(v["type"] for v in p[field])
        total += max(sum(a.values()), sum(b.values()))-sum((a & b).values())
    return total


def initial_mapping(g, p):
    """Feasible witness only; references never constrain the exact solver."""
    import numpy as np
    from scipy.optimize import linear_sum_assignment
    gn, pn = validate_graph(g), validate_graph(p)
    mapping, used = {}, set()
    for n in g["nodes"]:
        ref = "D:"+str(n.get("prediction_ref"))
        if n["kind"] == "device" and ref in pn and ref not in used:
            mapping[n["id"]] = ref
            used.add(ref)
    for kind in ("device", "net"):
        ga = [n for n in g["nodes"] if n["kind"] == kind and n["id"] not in mapping]
        pa = [n for n in p["nodes"] if n["kind"] == kind and n["id"] not in used]
        if not ga or not pa:
            continue
        weights = np.zeros((len(ga), len(pa)))
        if kind == "net":
            aa, bb = defaultdict(Counter), defaultdict(Counter)
            for e in g["edges"]:
                if e["u"] in mapping:
                    aa[e["v"]][(mapping[e["u"]], e["type"])] += 1
            for e in p["edges"]:
                bb[e["v"]][(e["u"], e["type"])] += 1
            for i, a in enumerate(ga):
                for j, b in enumerate(pa):
                    left, right = aa[a["id"]], bb[b["id"]]
                    same = sum((left & right).values())
                    la, lb = Counter(), Counter()
                    for (owner, _), count in left.items(): la[owner] += count
                    for (owner, _), count in right.items(): lb[owner] += count
                    weights[i, j] = 2+same+sum((la & lb).values())
        else:
            for i, a in enumerate(ga):
                for j, b in enumerate(pa):
                    weights[i, j] = 2-(a["type"] != b["type"])
        rows, cols = linear_sum_assignment(-weights)
        for i, j in zip(rows, cols):
            mapping[ga[i]["id"]] = pa[j]["id"]
            used.add(pa[j]["id"])
    return mapping


def isomorphic_mapping(g, p):
    if len(g["nodes"]) != len(p["nodes"]) or len(g["edges"]) != len(p["edges"]):
        return None
    if histogram_lower_bound(g, p):
        return None
    import networkx as nx
    def convert(graph):
        result = nx.MultiGraph()
        result.add_nodes_from((n["id"], dict(type=n["type"])) for n in graph["nodes"])
        for e in graph["edges"]:
            result.add_edge(e["u"], e["v"], key=e["id"], type=e["type"])
        return result
    matcher = nx.algorithms.isomorphism.MultiGraphMatcher(convert(g), convert(p),
        node_match=lambda a, b: a["type"] == b["type"],
        edge_match=lambda a, b: Counter(v["type"] for v in a.values()) == Counter(v["type"] for v in b.values()))
    return matcher.mapping if matcher.is_isomorphic() else None


def solve_ged(g, p, time_limit=60):
    import numpy as np
    import scipy
    from scipy.optimize import Bounds, LinearConstraint, milp
    from scipy.sparse import coo_matrix
    started = time.monotonic()
    gn, pn = validate_graph(g), validate_graph(p)
    denominator = graph_counts(g)["entities"]
    lower = histogram_lower_bound(g, p)
    witness = initial_mapping(g, p)
    upper = mapping_cost(g, p, witness)
    method, solver_status, model_size = "histogram_bound_and_edit_witness", None, None
    if lower != upper:
        iso = isomorphic_mapping(g, p)
        if iso is not None:
            witness, upper, lower, method = iso, 0, 0, "typed_multigraph_isomorphism"
    if lower != upper and gn and pn and time_limit > 0:
        gnodes, pnodes = list(gn), list(pn)
        x, coefficients, integral = {}, [], []
        for u in gnodes:
            for v in pnodes:
                x[u, v] = len(coefficients)
                coefficients.append(-2+int(gn[u]["type"] != pn[v]["type"]))
                integral.append(1)
        node_rows = [[x[u, v] for v in pnodes] for u in gnodes] + [[x[u, v] for u in gnodes] for v in pnodes]
        edge_rows_g, edge_rows_p, compatibility = defaultdict(list), defaultdict(list), defaultdict(list)
        for i, ge in enumerate(g["edges"]):
            for j, pe in enumerate(p["edges"]):
                for a, b in ((pe["u"], pe["v"]), (pe["v"], pe["u"])):
                    yi = len(coefficients)
                    coefficients.append(-2+int(ge["type"] != pe["type"]))
                    # With an integral node mapping, the edge subproblem is a
                    # bipartite assignment polytope, whose optimum is integral.
                    integral.append(0)
                    edge_rows_g[i].append(yi)
                    edge_rows_p[j].append(yi)
                    compatibility[i, ge["u"], a].append(yi)
                    compatibility[i, ge["v"], b].append(yi)
        ar, ac, av, row_upper = [], [], [], []
        def add_row(terms, bound):
            r = len(row_upper)
            for index, value in terms:
                ar.append(r); ac.append(index); av.append(value)
            row_upper.append(bound)
        for indices in node_rows + list(edge_rows_g.values()) + list(edge_rows_p.values()):
            add_row(((i, 1) for i in indices), 1)
        for (_, u, v), indices in compatibility.items():
            add_row([(i, 1) for i in indices]+[(x[u, v], -1)], 0)
        baseline = len(gn)+len(pn)+len(g["edges"])+len(p["edges"])
        # A known legal edit path supplies a safe upper bound, not a forced map.
        add_row(enumerate(coefficients), upper-baseline+1e-7)
        matrix = coo_matrix((av, (ar, ac)), shape=(len(row_upper), len(coefficients))).tocsc()
        result = milp(np.array(coefficients, float), integrality=np.array(integral, np.uint8),
            bounds=Bounds(0, 1), constraints=LinearConstraint(matrix, -np.inf, np.array(row_upper)),
            options=dict(time_limit=float(time_limit), mip_rel_gap=0.0, presolve=True))
        method = "unit_cost_ged_milp"
        solver_status = dict(code=int(result.status), message=str(result.message), scipy_version=scipy.__version__)
        model_size = dict(variables=len(coefficients), binary_node_assignments=len(x), constraints=len(row_upper))
        if getattr(result, "x", None) is not None:
            candidate = {u: v for (u, v), index in x.items() if result.x[index] > 0.5}
            candidate_cost = mapping_cost(g, p, candidate)
            if candidate_cost < upper:
                witness, upper = candidate, candidate_cost
            expected = baseline + float(result.fun)
            if abs(candidate_cost-expected) > 1e-4:
                raise RuntimeError(f"GED witness/model objective mismatch: {candidate_cost} / {expected}")
        dual = getattr(result, "mip_dual_bound", None)
        if dual is not None and math.isfinite(dual):
            lower = max(lower, int(math.ceil(baseline+float(dual)-1e-5)))
        if result.status == 0:
            if getattr(result, "x", None) is None:
                raise RuntimeError("Optimal GED solver returned no edit witness")
            lower = upper
    cost, operations = mapping_cost(g, p, witness, include_operations=True)
    if cost != upper or lower > upper:
        raise RuntimeError("Invalid GED certificate")
    exact = lower == upper
    return dict(protocol=PROTOCOL, status="exact" if exact else "bounded", exact=exact,
                ged=upper if exact else None,
                ned=(upper if exact else (lower+upper)/2)/denominator if denominator else None,
                ned_is_estimate=not exact,
                ned_value_method="exact" if exact else "bounds_midpoint",
                ged_lower_bound=lower, ged_upper_bound=upper,
                ned_lower_bound=lower/denominator if denominator else None,
                ned_upper_bound=upper/denominator if denominator else None,
                normalization_gt_entities=denominator, gt_counts=graph_counts(g), prediction_counts=graph_counts(p),
                method=method, solver=solver_status, model_size=model_size,
                time_limit_seconds=time_limit, elapsed_seconds=round(time.monotonic()-started, 4),
                best_edit_witness=operations,
                graph_sha256=hashlib.sha256(json.dumps(dict(gt=g, prediction=p), sort_keys=True).encode()).hexdigest())


def evaluate_ned(gt, debug, alignment, time_limit=60, cache=None):
    physical = {(x["kind"], x["prediction_id"]): x["endpoint_id"] for x in alignment["identity"]["physical_mapping"]}
    excluded_gt = alignment["scope"]["excluded_gt_endpoint_ids"]
    excluded_prediction = alignment["scope"]["excluded_prediction_component_ids"]
    result = {}
    for key, scoped in (("full", False), ("scoped", True)):
        g, p = build_graphs(gt, debug, scoped, physical, excluded_gt, excluded_prediction)
        cache_key = hashlib.sha256(json.dumps(dict(gt=g, prediction=p), sort_keys=True).encode()).hexdigest()
        value = cache.get(cache_key) if cache is not None else None
        if value is None:
            value = solve_ged(g, p, time_limit)
            if cache is not None:
                cache[cache_key] = value
        value = dict(value)
        value["ned"] = reported_ned(value)
        value["ned_is_estimate"] = value["ned"] is not None and not value["exact"]
        value["ned_value_method"] = "exact" if value["exact"] else "bounds_midpoint"
        result[key] = value
    result["definition"] = dict(paper=PAPER, formula="GED / (GT devices + GT nets + GT connected ports)",
        ned_reporting_policy="exact_else_bounds_midpoint",
        costs=dict(node_insert=1, node_delete=1, node_substitute=1, edge_insert=1, edge_delete=1, edge_substitute=1),
        equal_type_substitution_cost=0, passive_ports_interchangeable=True, matching="unrestricted typed graph edit mapping; IDs and positions ignored",
        pegt_adaptations=["Preserve drawn-only physical nets and ground/arrow/terminal objects; no invisible global ground merging",
                          "Distinct chip printed pin numbers, names and pad roles; ordinary symmetric ports interchangeable",
                          "Connected ports are edges; unwired pin identity/open-state remains evaluated by existing separate metrics",
                          "Device values, chip model text and drawing-marker positions are not graph type labels"])
    return result


def reported_ned(value):
    """Exact NED when proven; otherwise use the certified bounds' midpoint."""
    if value.get("exact"):
        return value.get("ned")
    lower, upper = value.get("ned_lower_bound"), value.get("ned_upper_bound")
    if lower is None or upper is None:
        return None
    return (lower + upper) / 2


def aggregate_ned(samples):
    result = {}
    for field in ("full", "scoped"):
        values = [r["ned"][field] for r in samples if "ned" in r and r["ned"].get(field)]
        exact = [r for r in values if r["exact"] and r["ned"] is not None]
        all_exact = len(exact) == len(samples)
        reported = [reported_ned(r) for r in values]
        complete = bool(samples) and len(reported) == len(samples) and all(v is not None for v in reported)
        result[field] = dict(expected_sample_count=len(samples), computed_sample_count=len(values), exact_sample_count=len(exact),
            bounded_sample_count=sum(not r["exact"] for r in values), complete_exact=all_exact,
            mean_ned=sum(reported)/len(samples) if complete else None,
            complete_values=complete,
            estimated_sample_count=sum(not r["exact"] and reported_ned(r) is not None for r in values),
            mean_ned_is_estimate=complete and not all_exact,
            reporting_policy="exact_else_bounds_midpoint",
            mean_ned_exact_subset=sum(r["ned"] for r in exact)/len(exact) if exact else None,
            mean_ned_lower_bound=sum(r["ned_lower_bound"] for r in values)/len(samples) if len(values) == len(samples) and samples else None,
            mean_ned_upper_bound=sum(r["ned_upper_bound"] for r in values)/len(samples) if len(values) == len(samples) and samples else None,
            total_ged=sum(r["ged"] for r in exact) if all_exact else None,
            total_gt_entities=sum(r["normalization_gt_entities"] for r in values),
            zero_ned_sample_count=sum(r["exact"] and r["ged"] == 0 for r in values),
            bounded_samples=[r["sample_id"] for r in samples if "ned" in r and r["ned"].get(field) and not r["ned"][field]["exact"]])
    return result
