#Граф мошенничества: клиенты связаны общими сущностями (device_id, ip_address, phone_hash).
#Один и тот же код строит point-in-time снимки для обучения и снимок на момент
#инференса — train/serve skew исключён.
#
#Сигналы (для клиента в момент t):
#  graph_component_size        — размер связной компоненты (аккаунты кольца)
#  graph_neighbors_count       — прямые соседи (аккаунты, делящие хотя бы одну сущность)
#  graph_fraud_neighbors       — соседи с подтверждённым фродом (метка подтверждена ДО t)
#  graph_fraud_component       — подтверждённый фрод в компоненте (до t)
#  graph_component_fraud_ratio — доля подтверждённого фрода в компоненте
#  graph_max_shared_accounts   — максимум аккаунтов на одну сущность клиента
#  graph_shared_entities       — число сущностей клиента, которые делят с другими
#  graph_fraud_hops2           — подтверждённый фрод на расстоянии 2 шагов (через соседа)

from typing import Dict, Iterable, Optional, Set, Tuple

GRAPH_FEATURES = [
    'graph_component_size', 'graph_neighbors_count', 'graph_fraud_neighbors',
    'graph_fraud_component', 'graph_component_fraud_ratio', 'graph_max_shared_accounts',
    'graph_shared_entities', 'graph_fraud_hops2',
]

GRAPH_DEFAULTS = {
    'graph_component_size': 1.0, 'graph_neighbors_count': 0.0, 'graph_fraud_neighbors': 0.0,
    'graph_fraud_component': 0.0, 'graph_component_fraud_ratio': 0.0,
    'graph_max_shared_accounts': 1.0, 'graph_shared_entities': 0.0, 'graph_fraud_hops2': 0.0,
}


class FraudGraph:
    """Инкрементальный граф: клиенты <-> сущности (device/ip/phone).

    Union-find даёт компоненты, словари entity_owners — прямых соседей.
    Поддерживает два режима:
      - point-in-time (обучение): вызывающий добавляет события в хронологическом порядке
      - snapshot (инференс): добавляет все известные события до as_of и один раз опрашивает клиента
    """

    def __init__(self):
        self.parent: Dict[Tuple[str, object], Tuple[str, object]] = {}
        self.comp_clients: Dict[Tuple[str, object], Set[int]] = {}
        self.comp_fraud: Dict[Tuple[str, object], Set[int]] = {}
        self.entity_owners: Dict[Tuple[str, object], Set[int]] = {}
        self.client_entities: Dict[int, Set[Tuple[str, object]]] = {}
        self.fraud_clients: Set[int] = set()
        self._known_clients: Set[int] = set()

    #--- union-find ---
    def _find(self, node):
        parent = self.parent.setdefault(node, node)
        if parent != node:
            self.parent[node] = self._find(parent)
        return self.parent[node]

    def _ensure_node(self, node):
        root = self._find(node)
        if node not in self.comp_clients:
            self.comp_clients[node] = {node[1]} if node[0] == 'c' else set()
            self.comp_fraud[node] = set()
        return root

    def _union(self, a, b):
        ra, rb = self._find(a), self._find(b)
        if ra == rb:
            return ra
        #ранг не нужен: объёмы малы; объединяем меньший в больший
        if len(self.comp_clients[ra]) < len(self.comp_clients[rb]):
            ra, rb = rb, ra
        self.parent[rb] = ra
        self.comp_clients[ra] |= self.comp_clients[rb]
        self.comp_fraud[ra] |= self.comp_fraud[rb]
        del self.comp_clients[rb]
        del self.comp_fraud[rb]
        return ra

    #--- события ---
    def add_client(self, client_id: int, phone_hash: Optional[str] = None):
        cnode = ('c', int(client_id))
        self._ensure_node(cnode)
        self._known_clients.add(int(client_id))
        self.client_entities.setdefault(int(client_id), set())
        if phone_hash:
            self._link(client_id, 'p', phone_hash)

    def add_session(self, client_id: int, device_id: Optional[str], ip_address: Optional[str]):
        cid = int(client_id)
        if cid not in self._known_clients:
            self.add_client(cid)
        if device_id:
            self._link(cid, 'd', device_id)
        if ip_address:
            self._link(cid, 'i', ip_address)

    def _link(self, client_id: int, kind: str, value: str):
        client_id = int(client_id)
        enode = (kind, str(value))
        self._ensure_node(enode)
        self.entity_owners.setdefault(enode, set()).add(client_id)
        self.client_entities.setdefault(client_id, set()).add(enode)
        self._union(('c', client_id), enode)

    def mark_fraud(self, client_id: int):
        """Подтверждённый фрод-клиент (метка уже наступила по времени)."""
        cid = int(client_id)
        self.fraud_clients.add(cid)
        root = self._find(('c', cid))
        self.comp_fraud.setdefault(root, set()).add(cid)

    #--- признаки ---
    def features_for(self, client_id: int) -> Dict[str, float]:
        cid = int(client_id)
        cnode = ('c', cid)
        if cid not in self._known_clients:
            return dict(GRAPH_DEFAULTS)
        root = self._find(cnode)
        comp = self.comp_clients.get(root, {cid})
        comp_fraud = self.comp_fraud.get(root, set())

        entities = self.client_entities.get(cid, set())
        neighbors: Set[int] = set()
        max_shared = 1
        shared_entities = 0
        for e in entities:
            owners = self.entity_owners.get(e, set())
            if len(owners) > 1:
                shared_entities += 1
            max_shared = max(max_shared, len(owners))
            neighbors |= (owners - {cid})
        fraud_neighbors = len(neighbors & self.fraud_clients)

        hops2: Set[int] = set()
        for n in neighbors:
            for e in self.client_entities.get(n, set()):
                hops2 |= (self.entity_owners.get(e, set()) - neighbors - {cid})
        fraud_hops2 = len(hops2 & self.fraud_clients)

        return {
            'graph_component_size': float(len(comp)),
            'graph_neighbors_count': float(len(neighbors)),
            'graph_fraud_neighbors': float(fraud_neighbors),
            'graph_fraud_component': float(len(comp_fraud)),
            'graph_component_fraud_ratio': round(len(comp_fraud) / max(1, len(comp)), 4),
            'graph_max_shared_accounts': float(max_shared),
            'graph_shared_entities': float(shared_entities),
            'graph_fraud_hops2': float(fraud_hops2),
        }


def build_point_in_time_graph(clients, sessions, confirmed_returns, returns_to_score):
    """Обучение: хронологический проход событий.

    clients: перечислимое (client_id, phone_hash, created_at)
    sessions: перечислимое (client_id, device_id, ip_address, login_timestamp)
    confirmed_returns: перечислимое (client_id, labeled_at) — только confirmed_fraud с известным labeled_at
    returns_to_score: перечислимое (return_id, client_id, created_at)

    Возвращает {return_id: {graph_*: value}} — состояние графа строго на момент возврата.
    """
    events = []
    for cid, phone, created in clients:
        events.append((created, 1, 'client', (int(cid), phone)))
    for cid, dev, ip, ts in sessions:
        events.append((ts, 2, 'session', (int(cid), dev, ip)))
    for cid, labeled_at in confirmed_returns:
        events.append((labeled_at, 3, 'fraud', int(cid)))
    for rid, cid, created in returns_to_score:
        events.append((created, 0, 'query', (rid, int(cid))))

    #строгое «до момента возврата»: запрос (priority 0) обрабатывается РАНЬШЕ событий
    #с тем же timestamp — клиент/сессия/метка в ту же секунду ещё не видны (как и в SQL `< as_of`)
    events.sort(key=lambda e: (e[0], e[1]))
    g = FraudGraph()
    out: Dict[int, Dict[str, float]] = {}
    for _, _, kind, payload in events:
        if kind == 'client':
            g.add_client(payload[0], payload[1])
        elif kind == 'session':
            g.add_session(payload[0], payload[1], payload[2])
        elif kind == 'fraud':
            g.mark_fraud(payload)
        else:
            rid, cid = payload
            out[rid] = g.features_for(cid)
    return out


def build_snapshot_graph(clients, sessions, confirmed_returns) -> FraudGraph:
    """Инференс: один снимок из всех событий до as_of."""
    g = FraudGraph()
    for cid, phone in clients:
        g.add_client(int(cid), phone)
    for cid, dev, ip in sessions:
        g.add_session(int(cid), dev, ip)
    for cid in confirmed_returns:
        g.mark_fraud(int(cid))
    return g
