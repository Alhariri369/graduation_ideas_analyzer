import asyncio
from dataclasses import dataclass

from fastapi import FastAPI
from httpx import ASGITransport, AsyncClient

from app.api import dependencies
from app.api.v1.router import api_router
from app.main import app as main_app
from app.schemas.paper import PaperCreate, PaperUpdate
from app.schemas.validation import ValidationResponse


@dataclass
class PaperRecord:
    id: int
    external_id: str
    title: str
    abstract: str
    keywords: str | None = None


class FakePaperService:
    def __init__(self):
        self.papers: list[PaperRecord] = [
            PaperRecord(
                id=1,
                external_id="uuid-200",
                title="Seed Paper",
                abstract="Seed abstract",
                keywords="seed",
            )
        ]

    async def create_paper(self, paper: PaperCreate):
        record = PaperRecord(
            id=len(self.papers) + 1,
            external_id=paper.external_id,
            title=paper.title,
            abstract=paper.abstract,
            keywords=paper.keywords,
        )
        self.papers.append(record)
        return record

    async def get_all_papers(self, skip=0, limit=100):
        return self.papers[skip : skip + limit]

    async def get_paper_by_external_id(self, external_id: str):
        for paper in self.papers:
            if paper.external_id == external_id:
                return paper
        return None

    async def update_paper(self, paper_id: int, paper: PaperUpdate):
        for record in self.papers:
            if record.id == paper_id:
                for field, value in paper.model_dump(exclude_unset=True).items():
                    setattr(record, field, value)
                return record
        return None

    async def delete_paper(self, paper_id: int):
        for idx, record in enumerate(self.papers):
            if record.id == paper_id:
                del self.papers[idx]
                return True
        return False

    async def get_all_ids(self):
        return {paper.id for paper in self.papers}

    async def count_papers(self):
        return len(self.papers)


class FakeVectorStore:
    def __init__(self):
        self.added: list[tuple[int, str, str]] = []
        self.persisted = False
        self.full_synced = False
        self.full_rebuilt = False

    def __len__(self):
        return len(self.added)

    async def index_paper(self, paper):
        self.added.append((paper.id, paper.external_id, paper.title))

    def get_contents(self):
        return [paper_id for paper_id, _, _ in self.added]

    async def check_sync(self, ids):
        faiss_ids = set(self.get_contents())
        return {
            "is_sync": ids == faiss_ids,
            "missing_from_faiss": sorted(ids - faiss_ids),
            "extra_in_faiss": sorted(faiss_ids - ids),
        }

    async def persist(self):
        self.persisted = True

    async def full_sync(self, paper_service):
        self.full_synced = True

    async def full_rebuild(self, paper_service):
        self.full_rebuilt = True


class FakeValidationService:
    async def validate_idea(self, idea):
        return ValidationResponse(
            is_novel=True,
            message=f"Validated {idea.title}",
            similar_papers=[],
        )


async def _build_client():
    app = FastAPI()
    app.include_router(api_router, prefix="/api/v1")

    paper_service = FakePaperService()
    vector_store = FakeVectorStore()

    app.dependency_overrides[dependencies.get_paper_service] = lambda: paper_service
    app.dependency_overrides[dependencies.get_faiss_mgr] = lambda: vector_store
    app.dependency_overrides[dependencies.get_llm_service] = lambda: None
    app.dependency_overrides[dependencies.get_validation_service] = lambda: (
        FakeValidationService()
    )

    transport = ASGITransport(app=app)
    client = AsyncClient(transport=transport, base_url="http://testserver")
    return client, vector_store


async def _exercise_api_contracts():
    client, vector_store = await _build_client()
    async with client:
        create_response = await client.post(
            "/api/v1/papers/",
            json={
                "external_id": "uuid-201",
                "title": "Client Paper",
                "abstract": "A paper from a client app.",
                "keywords": "client, api",
            },
        )
        list_response = await client.get("/api/v1/papers/")
        detail_response = await client.get("/api/v1/papers/uuid-201")
        patch_response = await client.patch(
            "/api/v1/papers/uuid-201",
            json={"title": "Updated Client Paper"},
        )
        validate_response = await client.post(
            "/api/v1/validate/",
            json={
                "title": "Idea",
                "abstract": "Idea abstract",
                "keywords": "idea keywords",
            },
        )
        dashboard_response = await client.get("/api/v1/dashboard/")
        index_response = await client.get("/api/v1/dashboard/index-contents")
        sync_status_response = await client.get("/api/v1/faiss_sync/sync/status")
        persist_response = await client.post("/api/v1/faiss_sync/sync")
        full_sync_response = await client.post("/api/v1/faiss_sync/sync/full")
        full_rebuild_response = await client.post(
            "/api/v1/faiss_sync/sync/full-rebuild"
        )
        metrics_response = await client.get("/api/v1/metrics/")
        delete_response = await client.delete("/api/v1/papers/uuid-201")

    return {
        "create": create_response,
        "list": list_response,
        "detail": detail_response,
        "patch": patch_response,
        "validate": validate_response,
        "dashboard": dashboard_response,
        "index": index_response,
        "sync_status": sync_status_response,
        "persist": persist_response,
        "full_sync": full_sync_response,
        "full_rebuild": full_rebuild_response,
        "metrics": metrics_response,
        "delete": delete_response,
        "vector_store": vector_store,
    }


def test_api_contracts_with_dependency_overrides():
    result = asyncio.run(_exercise_api_contracts())

    assert result["create"].status_code == 201
    assert result["create"].json()["external_id"] == "uuid-201"
    assert result["vector_store"].added == [(2, "uuid-201", "Client Paper")]

    assert result["list"].status_code == 200
    assert [paper["external_id"] for paper in result["list"].json()] == [
        "uuid-200",
        "uuid-201",
    ]
    assert result["detail"].status_code == 200
    assert result["detail"].json()["title"] == "Client Paper"
    assert result["patch"].status_code == 200
    assert result["patch"].json()["title"] == "Updated Client Paper"

    assert result["validate"].status_code == 200
    assert result["validate"].json() == {
        "is_novel": True,
        "message": "Validated Idea",
        "similar_papers": [],
    }

    assert result["dashboard"].status_code == 200
    assert result["dashboard"].json() == {
        "total_papers": 2,
        "index_length": 1,
    }
    assert result["index"].status_code == 200
    assert result["index"].json() == [2]

    assert result["sync_status"].status_code == 200
    assert result["sync_status"].json() == {
        "is_sync": False,
        "missing_from_faiss": [1],
        "extra_in_faiss": [],
    }
    assert result["persist"].status_code == 200
    assert result["persist"].json() == {"message": "FAISS index synchronized to disk."}
    assert result["full_sync"].status_code == 200
    assert result["full_sync"].json() == {"message": "Full sync completed."}
    assert result["full_rebuild"].status_code == 200
    assert result["full_rebuild"].json() == {"message": "Full rebuild completed."}
    assert result["metrics"].status_code == 200
    assert result["delete"].status_code == 204
    assert result["vector_store"].persisted is True
    assert result["vector_store"].full_synced is True
    assert result["vector_store"].full_rebuilt is True


def test_main_app_imports_successfully():
    assert main_app.title == "Multilingual Paper Idea Validator"
