#Граф мошенничества: клиенты связаны общими сущностями (device_id, ip_address, phone_hash).
#Один и тот же код строит point-in-time снимки для обучения и снимок для инференса.
#
#Два слоя сигналов (для клиента в момент t):
#  A. Компоненты/соседи (union-find по всей истории до t):
#     graph_component_size, graph_neighbors_count, graph_fraud_neighbors, graph_fraud_component,
#     graph_component_fraud_ratio, graph_max_shared_accounts, graph_shared_entities, graph_fraud_hops2
#  B. Временные (оконные) связи — чтобы «старые» IP/устройства не раздували компоненты:
#     shared_device_24h / 7d / 30d   — чужие аккаунты на устройствах клиента за окно
#     shared_ip_1h / 24h / 7d        — чужие аккаунты на IP клиента за окно
#     device_reuse_count / ip_reuse_count — число чужих сессий на устройствах/IP клиента (вся история до t)
#     last_shared_event_days         — сколько дней прошло с последнего чужого события на сущностях клиента
#     graph_available                — 1, если граф посчитан; 0 — граф недоступен (деградация явная)
#
#Строгое «до момента возврата»: события с timestamp >= t не видны (см. build_point_in_time_graph).

from datetime import timedelta
from typing import Dict, List, Optional, Set, Tuple

BASE_GRAPH_FEATURES = [
    'graph_component_size', 'graph_neighbors_count', 'graph_fraud_neighbors',
    'graph_fraud_component', 'graph_component_fraud_ratio', 'graph_max_shared_accounts',
    'graph_shared_entities', 'graph_fraud_hops2',
]
TEMPORAL_GRAPH_FEATURES = [
    'shared_device_24h', 'shared_device_7d', 'shared_device_30d',
    'shared_ip_1h', 'shared_ip_24h', 'shared_ip_7d',
    'device_reuse_count', 'ip_reuse_count', 'last_shared_event_days',
]
GRAPH_FEATURES = BASE_GRAPH_FEATURES + TEMPORAL_GRAPH_FEATURES + ['graph_available']

GRAPH_DEFAULTS = {
    'graph_component_size': 1.0, 'graph_neighbors_count': 0.0, 'graph_fraud_neighbors': 0.0,
    'graph_fraud_component': 0.0, 'graph_component_fraud_ratio': 0.0,
    'graph_max_shared_accounts': 1.0, 'graph_shared_entities': 0.0, 'graph_fraud_hops2': 0.0,
    'shared_device_24h': 0.0, 'shared_device_7d': 0.0, 'shared_device_30d': 0.0,
    'shared_ip_1h': 0.0, 'shared_ip_24h': 0.0, 'shared_ip_7d': 0.0,
    'device_reuse_count': 0.0, 'ip_reuse_count': 0.0, 'last_shared_event_days': 999.0,
    'graph_available': 0.0,
}


class FraudGraph:
    """Инкрементальный граф: клиенты <-> сущности (device/ip/phone).

    Поддерживает два режима:
      - point-in-time (обучение): события добавляются в хронологическом порядке, запрос на момент t;
      - snapshot (инференс): добавляются все события строго до as_of, запрос с at=as_of.
    """

    def __init__(self):
        self.parent: Dict[Tuple[str, object], Tuple[str, object]] = {}
        self.comp_clients: Dict[Tuple[str, object], Set[int]] = {}
        self.comp_fraud: Dict[Tuple[str, object], Set[int]] = {}
        self.entity_owners: Dict[Tuple[str, object], Set[int]] = {}
        self.entity_events: Dict[Tuple[str, object], List[Tuple[object, int]]] = {}  # device/ip -> [(ts, cid)]
        self.client_entities: Dict[int, Set[Tuple[str, object]]] = {}
        self.fraud_clients: Set[int] = set()
        self._known_clients: Set[int] = set()
        self._max_ts = None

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
        if len(self.comp_clients[ra]) < len(self.comp_clients[rb]):
            ra, rb = rb, ra
        self.parent[rb] = ra
        self.comp_clients[ra] |= self.comp_clients[rb]
        self.comp_fraud[ra] |= self.comp_fraud[rb]
        del self.comp_clients[rb]
        del self.comp_fraud[rb]
        return ra

    #--- события ---
    def add_client(self, client_id: int, phone_hash: Optional[str] = None, ts=None):
        cnode = ('c', int(client_id))
        self._ensure_node(cnode)
        self._known_clients.add(int(client_id))
        self.client_entities.setdefault(int(client_id), set())
        if ts is not None:
            self._max_ts = ts if self._max_ts is None else max(self._max_ts, ts)
        if phone_hash:
            self._link(client_id, 'p', phone_hash)

    def add_session(self, client_id: int, device_id: Optional[str], ip_address: Optional[str], ts=None):
        cid = int(client_id)
        if cid not in self._known_clients:
            self.add_client(cid)
        if ts is not None:
            self._max_ts = ts if self._max_ts is None else max(self._max_ts, ts)
        if device_id:
            self._link(cid, 'd', device_id)
            if ts is not None:
                self.entity_events.setdefault(('d', str(device_id)), []).append((ts, cid))
        if ip_address:
            self._link(cid, 'i', ip_address)
            if ts is not None:
                self.entity_events.setdefault(('i', str(ip_address)), []).append((ts, cid))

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

    #--- вспомогательное для окон ---
    def _other_events(self, entities, cid: int, at):
        """События ДРУГИХ клиентов на сущностях: [(ts, other_cid)] с ts < at."""
        out = []
        for e in entities:
            for ts, c in self.entity_events.get(e, []):
                if c == cid or ts is None:
                    continue
                if at is not None and ts >= at:
                    continue
                out.append((ts, c))
        return out

    @staticmethod
    def _shared_in_window(events, at, hours):
        if at is None:
            return 0
        start = at - timedelta(hours=hours)
        return len({c for ts, c in events if ts >= start})

    #--- признаки ---
    def features_for(self, client_id: int, at=None) -> Dict[str, float]:
        cid = int(client_id)
        if cid not in self._known_clients:
            return {**GRAPH_DEFAULTS, 'graph_available': 1.0}
        if at is None:
            at = self._max_ts
        cnode = ('c', cid)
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

        #--- временные (оконные) признаки ---
        devices = {e for e in entities if e[0] == 'd'}
        ips = {e for e in entities if e[0] == 'i'}
        dev_events = self._other_events(devices, cid, at)
        ip_events = self._other_events(ips, cid, at)
        all_events = dev_events + ip_events
        if all_events and at is not None:
            last_ts = max(ts for ts, _ in all_events)
            last_days = round(max(0.0, (at - last_ts).total_seconds() / 86400.0), 3)
        else:
            last_days = 999.0

        return {
            'graph_component_size': float(len(comp)),
            'graph_neighbors_count': float(len(neighbors)),
            'graph_fraud_neighbors': float(fraud_neighbors),
            'graph_fraud_component': float(len(comp_fraud)),
            'graph_component_fraud_ratio': round(len(comp_fraud) / max(1, len(comp)), 4),
            'graph_max_shared_accounts': float(max_shared),
            'graph_shared_entities': float(shared_entities),
            'graph_fraud_hops2': float(fraud_hops2),
            'shared_device_24h': float(self._shared_in_window(dev_events, at, 24)),
            'shared_device_7d': float(self._shared_in_window(dev_events, at, 24 * 7)),
            'shared_device_30d': float(self._shared_in_window(dev_events, at, 24 * 30)),
            'shared_ip_1h': float(self._shared_in_window(ip_events, at, 1)),
            'shared_ip_24h': float(self._shared_in_window(ip_events, at, 24)),
            'shared_ip_7d': float(self._shared_in_window(ip_events, at, 24 * 7)),
            'device_reuse_count': float(len(dev_events)),
            'ip_reuse_count': float(len(ip_events)),
            'last_shared_event_days': float(last_days),
            'graph_available': 1.0,
        }


def build_point_in_time_graph(clients, sessions, confirmed_returns, returns_to_score):
    """Обучение: хронологический проход событий.

    clients: (client_id, phone_hash, created_at)
    sessions: (client_id, device_id, ip_address, login_timestamp)
    confirmed_returns: (client_id, labeled_at) — только confirmed_fraud с известным labeled_at
    returns_to_score: (return_id, client_id, created_at)

    Возвращает {return_id: {graph_*: value}} — состояние графа строго до момента возврата.
    """
    events = []
    for cid, phone, created in clients:
        events.append((created, 1, 'client', (int(cid), phone, created)))
    for cid, dev, ip, ts in sessions:
        events.append((ts, 2, 'session', (int(cid), dev, ip, ts)))
    for cid, labeled_at in confirmed_returns:
        events.append((labeled_at, 3, 'fraud', int(cid)))
    for rid, cid, created in returns_to_score:
        events.append((created, 0, 'query', (rid, int(cid), created)))

    #строгое «до момента возврата»: запрос (priority 0) обрабатывается РАНЬШЕ событий того же timestamp
    events.sort(key=lambda e: (e[0], e[1]))
    g = FraudGraph()
    out: Dict[int, Dict[str, float]] = {}
    for _, _, kind, payload in events:
        if kind == 'client':
            g.add_client(payload[0], payload[1], ts=payload[2])
        elif kind == 'session':
            g.add_session(payload[0], payload[1], payload[2], ts=payload[3])
        elif kind == 'fraud':
            g.mark_fraud(payload)
        else:
            rid, cid, created = payload
            out[rid] = g.features_for(cid, at=created)
    return out


def build_snapshot_graph(clients, sessions, confirmed_returns) -> FraudGraph:
    """Инференс: снимок из событий строго до as_of (фильтруется вызывающей стороной в SQL).
    clients: (client_id, phone_hash, created_at)
    sessions: (client_id, device_id, ip_address, login_timestamp)
    confirmed_returns: [client_id] (метки с labeled_at < as_of)"""
    g = FraudGraph()
    for row in clients:
        cid, phone = row[0], row[1]
        ts = row[2] if len(row) > 2 else None
        g.add_client(int(cid), phone, ts=ts)
    for row in sessions:
        cid, dev, ip = row[0], row[1], row[2]
        ts = row[3] if len(row) > 3 else None
        g.add_session(int(cid), dev, ip, ts=ts)
    for cid in confirmed_returns:
        g.mark_fraud(int(cid))
    return g


def graph_unavailable_features() -> Dict[str, float]:
    """Явный результат при ошибке графа: нули + graph_available=0 (не маскируется под норму)."""
    return {**GRAPH_DEFAULTS, 'graph_available': 0.0}
