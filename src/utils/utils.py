def jaccard_similarity(a: str, b: str) -> float:
    set_a = set(a.lower())
    set_b = set(b.lower())
    intersection = set_a & set_b
    union = set_a | set_b
    if not union:
        return 0.0
    return len(intersection) / len(union)

def best_jaccard_match(city_name: str, city_ids: list[str]) -> tuple[str, float]:
    best_id = None
    best_score = -1

    for city_id in city_ids:
        score = jaccard_similarity(city_name, city_id)
        if score > best_score:
            best_id = city_id
            best_score = score

    return best_id, best_score