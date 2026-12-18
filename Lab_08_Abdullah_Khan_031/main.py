"""Lab 8: Student Campus Guide.
PEAS: Performance = correct service and shortest valid route; Environment = fixed campus map;
Actuators = printed route and advice; Sensors = typed query. Graph is fully observable and
deterministic; student intent is partially observable from text.
"""
import re
from collections import deque

GRAPH = {'Helpdesk': ['Courtyard', 'Library'], 'Courtyard': ['Helpdesk', 'Registration Office', 'Finance Office'], 'Library': ['Helpdesk', 'IT Center'], 'Registration Office': ['Courtyard'], 'Finance Office': ['Courtyard'], 'IT Center': ['Library']}
SERVICES = {'Registration Office': (['register', 'registration', 'admission'], 'Visit Registration Office for enrollment.'), 'Finance Office': (['finance', 'fees', 'payment'], 'Visit Finance Office for payment guidance.'), 'Library': (['library', 'books', 'study'], 'Visit Library for study resources.'), 'IT Center': (['it', 'wifi', 'computer', 'internet'], 'Visit IT Center for technology support.')}
DEMO_QUERIES = ['I need help with the library', 'Where is the registration office?', 'How do I pay my fees?', 'Where can I buy a bicycle?']

def tokenize(query):
    return re.findall(r"[a-z0-9]+", query.lower())

def classify(tokens):
    scores = {service: len(set(tokens) & set(keywords))
              for service, (keywords, _) in SERVICES.items()}
    best = max(scores.values(), default=0)
    winners = [service for service, score in scores.items() if score == best]
    return winners[0] if best > 0 and len(winners) == 1 else None

def bfs(start, goal):
    queue = deque([[start]])
    visited = {start}
    trace = []
    while queue:
        path = queue.popleft()
        node = path[-1]
        trace.append(node)
        if node == goal:
            return path, trace
        for neighbor in GRAPH.get(node, []):
            if neighbor not in visited:
                visited.add(neighbor)
                queue.append(path + [neighbor])
    return [], trace

def respond(query):
    tokens = tokenize(query)
    service = classify(tokens)
    print("Tokens:", tokens)
    if service is None:
        print("No unique service matched. Please contact the campus helpdesk.")
        return None
    path, trace = bfs("Helpdesk", service)
    print("Service:", service)
    print("BFS visit order:", " -> ".join(trace))
    if not path:
        print("No route found. Please ask the helpdesk.")
        return None
    print("Route:", " -> ".join(path))
    print("Guidance:", SERVICES[service][1])
    return path

def demo():
    for query in DEMO_QUERIES:
        print("\nQuery:", query)
        respond(query)
    for destination in SERVICES:
        path, _ = bfs("Helpdesk", destination)
        assert path[0] == "Helpdesk" and path[-1] == destination
        assert all(b in GRAPH[a] for a, b in zip(path, path[1:]))
    assert classify(tokenize("unknown topic")) is None
    print("\nAll route and fallback checks passed.")

if __name__ == "__main__":
    import sys
    if "--demo" in sys.argv:
        demo()
    else:
        respond(input("Enter your campus query: "))
