"""Exercise the metadata-only detail seam on a disposable schema-v10 database."""

import json
import shutil
import sqlite3
from contextlib import closing

import pytest

from zeta.read_page import InvalidParams, TooLarge
from zeta.session_incarnation import create_incarnation, current_owner
from zeta.telemetry import facts
from zeta.telemetry.owner import HomeOwner
from zeta.telemetry.receiver import facts as projection
from zeta.telemetry.receiver import reader, store
from zeta.telemetry.viewer import OperationNotFound

SESSION = 'a' * 32
FIRST = '1' * 32
SECOND = '2' * 32
THIRD = '3' * 32
PARAMS = {'session_id': SESSION}


def fits(_):
    return True


def publish(home, session=SESSION):
    root = home / 'sessions' / session
    root.mkdir(parents=True)
    create_incarnation(root)
    return current_owner(home, session)


@pytest.fixture
def database(tmp_path):
    telemetry = tmp_path / 'telemetry'
    telemetry.mkdir(mode=0o700)
    (telemetry / 'home-id').write_text('f' * 32 + '\n')
    path = telemetry / 'telemetry.sqlite3'
    store.open_database(path)
    yield tmp_path, path


def record(home, path, owner, operation, *payloads):
    with closing(store._connect(path)) as db:
        for index, payload in enumerate(payloads):
            batch = facts.Batch(
                owner, operation, facts.Anchor('c' * 32, 1, (), 100, 50), 0,
                facts.Record(index, index, payload),
            )
            assert projection.commit(db, home, facts.decode(facts.encode(batch)), 0, admits_raw=lambda: True) == (None, 1)


def test_direct_detail_projects_typed_facts_and_never_returns_physical_owner(database):
    home, path = database
    owner = publish(home)
    record(home, path, owner, FIRST, facts.Operation(facts.Kind.MODEL, turn_id='turn', turn_number=4),
           facts.DecisionFact(facts.Decision.RETRY), facts.PhaseFact('dispatch', 0, 2),
           facts.VersionFact(facts.Dimension.MEDIA_TYPE, 'application/json'), facts.LinkFact('call', 'call-1'),
           facts.OperationOutcome(facts.Kind.MODEL, facts.Result.SUCCESS))
    record(home, path, HomeOwner('f' * 32), SECOND, facts.Operation(facts.Kind.PUBLICATION, subject_owner=owner))
    view = reader.TelemetryDetailReader(home)
    detail = view.session_detail({**PARAMS, 'operation_id': FIRST}, fits)
    item, = detail['items']
    assert detail['owner_state'] == 'live' and detail['next_cursor'] is None
    assert (item['turn_number'], item['started_ns'], item['terminal_kind'], item['fact_completeness']) == (4, 100, 'success', 'complete')
    assert [(r['ordinal'], r['kind'], r['subtype']) for r in item['facts']] == [
        (0, 'open', 'logical_call'), (1, 'decision', 'retry'), (2, 'phase', 'dispatch'),
        (3, 'version', 'media_type'), (4, 'link', 'call'), (5, 'terminal', 'logical_call'),
    ]
    assert item['facts'][2]['value']['end_ns'] == 2
    assert item['facts'][3]['value']['value'] == 'application/json'
    assert item['facts'][4]['value']['identity'] == 'call-1'
    assert item['facts'][5]['value']['result'] == 'success'
    with pytest.raises(OperationNotFound, match=SECOND):
        view.session_detail({**PARAMS, 'operation_id': SECOND}, fits)
    raw = json.dumps(detail)
    assert not any(key in raw for key in (owner.source_incarnation_id, 'subject_owner', 'current_owner', 'scalar_json', 'content'))


@pytest.mark.parametrize('selector', [{}, {'turn_id': 'turn'}, {'parent_operation_id': 'parent'}])
def test_pages_pin_view_and_use_v10_indexes(database, monkeypatch, selector):
    home, path = database
    owner = publish(home)
    opening = facts.Operation(facts.Kind.MODEL, turn_id='turn', parent_id='parent')
    record(home, path, owner, FIRST, opening)
    record(home, path, owner, SECOND, opening)
    queries = []
    view = reader.TelemetryDetailReader(home)
    connect = sqlite3.connect

    def trace_connect(*args, **kwargs):
        conn = connect(*args, **kwargs)
        conn.set_trace_callback(queries.append)
        return conn

    with monkeypatch.context() as patch:
        patch.setattr(sqlite3, 'connect', trace_connect)
        first = view.session_detail({**PARAMS, **selector, 'limit': 1}, fits)
        direct = view.session_detail({**PARAMS, 'operation_id': FIRST}, fits)
    assert first['items'] == direct['items']
    record(home, path, owner, THIRD, opening)
    cursor = first['next_cursor']
    with monkeypatch.context() as patch:
        patch.setattr(sqlite3, 'connect', trace_connect)
        last = view.session_detail({**PARAMS, **selector, 'cursor': cursor}, fits)
    assert [item['operation_id'] for item in last['items']] == [SECOND]
    assert last['as_of_sequence'] == first['as_of_sequence'] and last['next_cursor'] is None
    with pytest.raises(InvalidParams):
        view.session_detail({**PARAMS, 'turn_id': 'wrong', 'cursor': cursor}, fits)
    expected_index = {'turn_id': 'fact_turn_page', 'parent_operation_id': 'fact_parent_page'}.get(next(iter(selector), ''), 'fact_owner_page')
    with closing(connect(path)) as db:
        page_sql, continuation_sql = [sql for sql in queries if 'fact_operations' in sql and 'ORDER BY' in sql]
        direct_sql = next(sql for sql in queries if 'fact_operations' in sql and 'operation_id=' in sql and 'ORDER BY' not in sql)
        record_sql = next(sql for sql in queries if 'FROM fact_records' in sql)
        for sql, index in ((page_sql, expected_index), (continuation_sql, expected_index),
                           (direct_sql, 'sqlite_autoindex_fact_operations_1'),
                           (record_sql, 'sqlite_autoindex_fact_records_1')):
            plan = [row[3] for row in db.execute('EXPLAIN QUERY PLAN ' + sql)]
            assert any(f'USING INDEX {index}' in detail for detail in plan), plan
            assert not any('SCAN ' in detail or 'TEMP B-TREE' in detail for detail in plan), plan
    assert not any('content_' in sql or 'output_' in sql for sql in queries)



def test_page_does_not_replace_pruned_rows_or_reinterpret_completeness(database):
    home, path = database
    owner = publish(home)
    opening = facts.Operation(facts.Kind.MODEL)
    record(home, path, owner, FIRST, opening)
    record(home, path, owner, SECOND, opening)
    record(home, path, owner, THIRD, opening)
    with closing(store._connect(path)) as db:
        # This is a projection test, not a second test of the fact writer's loss classification.
        db.execute("UPDATE fact_operations SET completeness='telemetry_loss' WHERE operation_id=?", (FIRST,))
        db.execute("UPDATE fact_operations SET completeness='process_loss' WHERE operation_id=?", (THIRD,))
        db.commit()
    view = reader.TelemetryDetailReader(home)
    first = view.session_detail({**PARAMS, 'limit': 1}, fits)
    initial, = first['items']
    assert initial['terminal_kind'] is None and initial['fact_completeness'] == 'telemetry_loss'
    record(home, path, owner, '4' * 32, opening)
    with closing(store._connect(path)) as db:
        db.execute('DELETE FROM fact_operations WHERE operation_id=?', (SECOND,))
        db.commit()
    last = view.session_detail({**PARAMS, 'cursor': first['next_cursor']}, fits)
    remaining, = last['items']
    assert remaining['operation_id'] == THIRD and remaining['fact_completeness'] == 'process_loss'
    assert last['as_of_sequence'] == first['as_of_sequence'] and last['next_cursor'] is None

def test_frame_fit_returns_whole_prefix_and_resumes(database):
    home, path = database
    owner = publish(home)
    for operation in (FIRST, SECOND, THIRD):
        record(home, path, owner, operation, facts.Operation(facts.Kind.MODEL))
    view = reader.TelemetryDetailReader(home)
    page = view.session_detail(PARAMS, lambda value: len(value['items']) <= 2)
    assert [item['operation_id'] for item in page['items']] == [FIRST, SECOND]
    last = view.session_detail({**PARAMS, 'cursor': page['next_cursor']}, fits)
    assert [item['operation_id'] for item in last['items']] == [THIRD]
    for params in (PARAMS, {**PARAMS, 'operation_id': FIRST}):
        with pytest.raises(TooLarge):
            view.session_detail(params, lambda _: False)


@pytest.mark.platform
def test_deleted_replaced_and_cross_owner_operations(database):
    home, path = database
    owner = publish(home)
    foreign = publish(home, 'd' * 32)
    opening = facts.Operation(facts.Kind.MODEL)
    record(home, path, owner, FIRST, opening)
    record(home, path, owner, SECOND, opening)
    record(home, path, foreign, THIRD, opening)
    view = reader.TelemetryDetailReader(home)
    with pytest.raises(OperationNotFound, match=THIRD):
        view.session_detail({**PARAMS, 'operation_id': THIRD}, fits)
    cursor = view.session_detail({**PARAMS, 'limit': 1}, fits)['next_cursor']
    shutil.rmtree(home / 'sessions' / SESSION)
    assert view.session_detail({**PARAMS, 'cursor': cursor}, fits)['owner_state'] == 'deleted'
    publish(home)
    with pytest.raises(InvalidParams):
        view.session_detail({**PARAMS, 'cursor': cursor}, fits)
    with pytest.raises(OperationNotFound, match=FIRST):
        view.session_detail({**PARAMS, 'operation_id': FIRST}, fits)
    assert view.session_detail(PARAMS, fits)['items'] == []


@pytest.mark.platform
@pytest.mark.parametrize('replacement', [False, True])
def test_liveness_race_discards_fitted_result(database, replacement):
    home, path = database
    owner = publish(home)
    record(home, path, owner, FIRST, facts.Operation(facts.Kind.MODEL))

    def race(candidate):
        assert candidate['items'][0]['operation_id'] == FIRST
        shutil.rmtree(home / 'sessions' / SESSION)
        if replacement:
            publish(home)
        return True

    page = reader.TelemetryDetailReader(home).session_detail(PARAMS, race)
    assert page == {'schema': 'telemetry_session_detail.v1', 'session_id': SESSION, 'owner_state': 'deleted',
                    'as_of_sequence': None, 'items': [], 'next_cursor': None}


def test_detail_error_precedence(tmp_path):
    read = reader.TelemetryDetailReader(tmp_path).session_detail
    for invalid in ({'cursor': '!'}, {'limit': True}, {'unknown': 1}, {'turn_id': 'invalid\x00'},
                    {'operation_id': FIRST, 'limit': 1}, {'turn_id': 't', 'parent_operation_id': 'p'}):
        with pytest.raises(InvalidParams):
            read({**PARAMS, **invalid}, fits)
    with pytest.raises(reader.Unavailable):
        read(PARAMS, fits)
    path = tmp_path / 'telemetry' / 'telemetry.sqlite3'
    assert not path.exists()
    path.parent.mkdir()
    with closing(sqlite3.connect(path)) as db:
        with pytest.raises(reader.SchemaMismatch):
            read(PARAMS, fits)
        db.execute(f'PRAGMA user_version={store.SCHEMA_VERSION}')
        with pytest.raises(reader.SchemaMismatch):
            read(PARAMS, fits)
        db.execute('CREATE TABLE viewer_meta(schema_version INTEGER)')
        db.execute('INSERT INTO viewer_meta VALUES(9)')
        db.commit()
        with pytest.raises(reader.SchemaMismatch):
            read(PARAMS, fits)
