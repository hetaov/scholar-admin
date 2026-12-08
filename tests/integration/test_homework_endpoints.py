"""集成测试：作业发布接口（services/routes/homework.py）

覆盖：
- 小程序查询：GET /homework/class/{class_id}（未发布回 200+空 subjects，不 404）
- 管理端班级 CRUD + 级联改名 + force 删除
- 管理端作业 upsert（class_id+date 唯一）、raw_text 自动切分、列表分页筛选
- ID 契约：homework_id / item id 纯字符串，无 $oid / [object Object]
- X-Admin-Token 门控（enforce 语义：配了 token 不带 → 403）
"""
import pytest

from services.models.homework import HOMEWORK_COLLECTION
from services.routes.homework import router as homework_router


@pytest.fixture()
def hw_client(make_client):
    return make_client(homework_router)


def create_class(client, name="三年二班", grade="三年级"):
    resp = client.post("/homework/admin/classes", json={"name": name, "grade": grade})
    assert resp.status_code == 200, resp.text
    return resp.json()["data"]


def publish_homework(client, class_id, date="2026-12-07", **overrides):
    body = {
        "class_id": class_id,
        "date": date,
        "raw_text": "数学：1.口算题卡第18页，订正昨天试卷。2.默写生字，家长签字。",
        **overrides,
    }
    resp = client.post("/homework/admin/homeworks", json=body)
    assert resp.status_code == 200, resp.text
    return resp.json()["data"]


class TestAdminGuard:
    def test_open_in_dev_without_token(self, hw_client):
        # conftest 默认 AUTH_MODE 未配置 token → 放行
        resp = hw_client.get("/homework/admin/classes")
        assert resp.status_code == 200

    def test_403_when_token_configured_and_missing(self, hw_client, monkeypatch):
        monkeypatch.setattr("services.infra.auth.ADMIN_TOKEN", "secret-t")
        resp = hw_client.get("/homework/admin/classes")
        assert resp.status_code == 403
        ok = hw_client.get("/homework/admin/classes", headers={"X-Admin-Token": "secret-t"})
        assert ok.status_code == 200
        bad = hw_client.get("/homework/admin/classes", headers={"X-Admin-Token": "wrong"})
        assert bad.status_code == 403

    def test_public_query_never_gated(self, hw_client, monkeypatch):
        monkeypatch.setattr("services.infra.auth.ADMIN_TOKEN", "secret-t")
        resp = hw_client.get("/homework/class/cls-x?date=2026-12-07")
        assert resp.status_code == 200


class TestClassCrud:
    def test_create_list_update_delete(self, hw_client):
        cls = create_class(hw_client)
        assert cls["class_id"].startswith("cls-")
        assert cls["name"] == "三年二班"

        listed = hw_client.get("/homework/admin/classes").json()["data"]
        assert listed["total"] == 1

        resp = hw_client.put(
            f"/homework/admin/classes/{cls['class_id']}",
            json={"name": "三年三班", "grade": "三年级"},
        )
        assert resp.status_code == 200
        assert resp.json()["data"]["name"] == "三年三班"

        # 同名班级被拒（改名后原名可复用）
        dup = hw_client.post("/homework/admin/classes", json={"name": "三年三班"})
        assert dup.status_code == 400

        deleted = hw_client.delete(f"/homework/admin/classes/{cls['class_id']}")
        assert deleted.status_code == 200
        gone = hw_client.delete(f"/homework/admin/classes/{cls['class_id']}")
        assert gone.status_code == 404

    def test_delete_class_requires_force_when_homeworks_exist(self, hw_client, fake_db):
        cls = create_class(hw_client, name="四年一班")
        publish_homework(hw_client, cls["class_id"])
        refuse = hw_client.delete(f"/homework/admin/classes/{cls['class_id']}")
        assert refuse.status_code == 400
        assert "force" in refuse.json()["detail"]
        force = hw_client.delete(f"/homework/admin/classes/{cls['class_id']}?force=true")
        assert force.status_code == 200
        assert force.json()["deleted_homeworks"] == 1
        assert fake_db.all(HOMEWORK_COLLECTION) == []

    def test_class_rename_cascades_to_homework(self, hw_client):
        cls = create_class(hw_client, name="旧班名")
        hw = publish_homework(hw_client, cls["class_id"])
        assert hw["class_name"] == "旧班名"
        hw_client.put(
            f"/homework/admin/classes/{cls['class_id']}", json={"name": "新班名"}
        )
        got = hw_client.get(f"/homework/admin/homeworks/{hw['homework_id']}").json()["data"]
        assert got["class_name"] == "新班名"


class TestHomeworkUpsertAndQuery:
    def test_publish_and_mini_program_query(self, hw_client):
        cls = create_class(hw_client)
        hw = publish_homework(hw_client, cls["class_id"])
        # 自动切分：数学锚点 + 逗号切条（口算/订正分条）
        texts = [it["text"] for s in hw["subjects"] for it in s["items"]]
        assert "口算题卡第18页" in texts
        assert "订正昨天试卷" in texts
        assert hw["class_name"] == "三年二班"
        assert hw["total_count"] == len(texts)

        # ID 契约：纯字符串，无 Extended JSON 残留
        import json

        blob = json.dumps(hw, ensure_ascii=False)
        assert "$oid" not in blob and "[object Object]" not in blob

        queried = hw_client.get(
            f"/homework/class/{cls['class_id']}?date=2026-12-07"
        ).json()["data"]
        assert queried["total_count"] == hw["total_count"]
        assert queried["subjects"][0]["items"][0]["id"].startswith("it-")

    def test_unpublished_returns_empty_not_404(self, hw_client):
        body = hw_client.get("/homework/class/cls-none?date=2026-12-07")
        assert body.status_code == 200
        data = body.json()["data"]
        assert data["subjects"] == []
        assert data["total_count"] == 0

    def test_draft_not_visible_to_mini_program(self, hw_client):
        cls = create_class(hw_client, name="五年二班")
        publish_homework(hw_client, cls["class_id"], status="draft")
        body = hw_client.get(f"/homework/class/{cls['class_id']}?date=2026-12-07")
        assert body.json()["data"]["total_count"] == 0

    def test_same_class_date_upsert_overwrites(self, hw_client):
        cls = create_class(hw_client)
        first = publish_homework(hw_client, cls["class_id"])
        second = publish_homework(
            hw_client, cls["class_id"], raw_text="数学：背诵乘法口诀。"
        )
        assert second["homework_id"] == first["homework_id"]  # 覆盖同档，不新增
        texts = [it["text"] for s in second["subjects"] for it in s["items"]]
        assert texts == ["背诵乘法口诀"]
        listed = hw_client.get(
            f"/homework/admin/homeworks?class_id={cls['class_id']}"
        ).json()
        assert listed["total"] == 1

    def test_explicit_subjects_skip_parsing(self, hw_client):
        cls = create_class(hw_client, name="六年一班")
        resp = hw_client.post(
            "/homework/admin/homeworks",
            json={
                "class_id": cls["class_id"],
                "date": "2026-12-08",
                "raw_text": "",
                "subjects": [
                    {
                        "key": "english",
                        "label": "英语",
                        "items": [{"text": "跟读课文10分钟", "badges": ["recite"]}],
                    }
                ],
            },
        )
        assert resp.status_code == 200
        hw = resp.json()["data"]
        assert hw["subjects"][0]["key"] == "english"
        assert hw["subjects"][0]["items"][0]["badges"] == ["recite"]
        assert hw["subjects"][0]["items"][0]["id"].startswith("it-")

    def test_update_preserves_item_ids_when_structure_unchanged(self, hw_client):
        cls = create_class(hw_client, name="三年五班")
        hw = publish_homework(hw_client, cls["class_id"])
        old_ids = [it["id"] for s in hw["subjects"] for it in s["items"]]
        edited = [dict(it, text=it["text"] + "（已批改）") for s in hw["subjects"] for it in s["items"]]
        resp = hw_client.put(
            f"/homework/admin/homeworks/{hw['homework_id']}",
            json={"subjects": [{"key": "math", "label": "数学", "items": edited}]},
        )
        new_ids = [it["id"] for it in resp.json()["data"]["subjects"][0]["items"]]
        assert new_ids == old_ids  # 勾选进度不被误重置

    def test_validation_errors(self, hw_client):
        assert (
            hw_client.post("/homework/admin/homeworks", json={"class_id": "", "date": "2026-12-07"}).status_code
            == 400
        )
        cls = create_class(hw_client, name="七年三班")
        assert (
            hw_client.post(
                "/homework/admin/homeworks",
                json={"class_id": cls["class_id"], "date": "12/07", "raw_text": "数学：口算。"},
            ).status_code
            == 400
        )
        assert (
            hw_client.post(
                "/homework/admin/homeworks",
                json={"class_id": "cls-none", "date": "2026-12-07", "raw_text": "数学：口算。"},
            ).status_code
            == 400
        )

    def test_list_filter_and_pagination(self, hw_client):
        cls = create_class(hw_client, name="八年一班")
        publish_homework(hw_client, cls["class_id"], date="2026-12-01")
        publish_homework(hw_client, cls["class_id"], date="2026-12-02")
        publish_homework(hw_client, cls["class_id"], date="2026-12-03", status="draft")
        published = hw_client.get(
            f"/homework/admin/homeworks?class_id={cls['class_id']}&status=published"
        ).json()
        assert published["total"] == 2
        paged = hw_client.get(
            f"/homework/admin/homeworks?class_id={cls['class_id']}&page=2&page_size=2"
        ).json()
        assert paged["page"] == 2
        assert len(paged["records"]) == 1
        dates = [r["date"] for r in hw_client.get(
            f"/homework/admin/homeworks?class_id={cls['class_id']}"
        ).json()["records"]]
        assert dates == sorted(dates, reverse=True)  # 按日期倒序

    def test_delete_homework(self, hw_client):
        cls = create_class(hw_client, name="九年一班")
        hw = publish_homework(hw_client, cls["class_id"])
        resp = hw_client.delete(f"/homework/admin/homeworks/{hw['homework_id']}")
        assert resp.status_code == 200
        again = hw_client.delete(f"/homework/admin/homeworks/{hw['homework_id']}")
        assert again.status_code == 404


class TestCloudBaseInsertId:
    def test_create_fills_id_when_insert_returns_empty_ids(self, hw_client, fake_db, monkeypatch):
        """云托管 NoSQL 的 _id 由服务端生成，insert 返回 ids=['']；路由须按唯一键回查补齐。"""
        cls = create_class(hw_client, name="云端插入班")
        original_insert = fake_db.insert

        async def cloud_style_insert(collection, data):
            result = await original_insert(collection, data)
            return {**result, "ids": [""]}

        monkeypatch.setattr(fake_db, "insert", cloud_style_insert)

        hw = publish_homework(hw_client, cls["class_id"], date="2026-12-09")
        assert hw["homework_id"]
        listed = hw_client.get(
            f"/homework/admin/homeworks?class_id={cls['class_id']}"
        ).json()["records"]
        assert listed[0]["homework_id"] == hw["homework_id"]


class TestObjectIdFilter:
    def test_admin_get_and_delete_match_object_id_docs(self, hw_client, fake_db):
        """线上 _id 是 24 位 ObjectId，字符串过滤命不中；须用 $oid 形式匹配。"""
        oid = "6b17b26365dec396b6a59e3f"
        fake_db.add(HOMEWORK_COLLECTION, {
            "_id": oid,
            "class_id": "cls-oid",
            "class_name": "OID班",
            "date": "2026-12-10",
            "status": "published",
            "raw_text": "数学：口算。",
            "subjects": [{
                "key": "math", "label": "数学", "theme_key": "blue",
                "items": [{"id": "it-1", "text": "口算", "badges": [], "segments": []}],
            }],
            "total_count": 1,
        })

        resp = hw_client.get(f"/homework/admin/homeworks/{oid}")
        assert resp.status_code == 200, resp.text
        assert resp.json()["data"]["homework_id"] == oid

        resp = hw_client.delete(f"/homework/admin/homeworks/{oid}")
        assert resp.status_code == 200, resp.text
        assert fake_db.all(HOMEWORK_COLLECTION) == []


class TestHomeworkHistory:
    def test_history_published_only_desc_by_date(self, hw_client):
        cls = create_class(hw_client, name="历史班")
        cid = cls["class_id"]
        publish_homework(hw_client, cid, date="2026-12-05")
        publish_homework(hw_client, cid, date="2026-12-07", status="draft")
        publish_homework(hw_client, cid, date="2026-12-06")

        resp = hw_client.get(f"/homework/class/{cid}/history")
        assert resp.status_code == 200
        data = resp.json()["data"]
        assert [it["date"] for it in data["items"]] == ["2026-12-06", "2026-12-05"]
        assert data["total"] == 2
        assert data["items"][0]["total_count"] > 0
        assert data["items"][0]["homework_id"]

    def test_history_empty_when_no_published(self, hw_client):
        cls = create_class(hw_client, name="空历史班")
        resp = hw_client.get(f"/homework/class/{cls['class_id']}/history")
        assert resp.status_code == 200
        assert resp.json()["data"] == {"items": [], "total": 0}


class TestParsePreview:
    def test_parse_endpoint_matches_engine(self, hw_client):
        resp = hw_client.post(
            "/homework/admin/parse",
            json={"raw_text": "语文：背诵古诗。数学：口算第18页。"},
        )
        assert resp.status_code == 200
        subjects = resp.json()["data"]["subjects"]
        assert [s["key"] for s in subjects] == ["chinese", "math"]

    def test_empty_raw_returns_empty(self, hw_client):
        resp = hw_client.post("/homework/admin/parse", json={"raw_text": "   "})
        assert resp.status_code == 200
        assert resp.json()["data"]["subjects"] == []
