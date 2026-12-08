import re

def base_category(name):
    return re.sub(r"_?[0-9]+$", "", name) if isinstance(name, str) else name


def class_thresholds(names, old_thresholds, default=0.45):
    old_names = {0: "arrow", 1: "capacitor", 2: "chip", 3: "ground", 4: "motor", 5: "resistor", 6: "zener_diode", 7: "mov", 8: "fuse", 9: "inductor"}
    by_name = {name: old_thresholds[i] for i, name in old_names.items()}
    return {int(i): float(by_name.get(base_category(name), default)) for i, name in names.items()}
