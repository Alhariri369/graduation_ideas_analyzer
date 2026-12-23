from app.schemas.paper import PaperCreate
from app.schemas.validation import IdeaSubmit, ValidationResponse
from app.utils.processing import build_text


def test_build_text_formats_paper_fields():
    assert (
        build_text("Arabic NLP", "A retrieval study.", "nlp, search")
        == "Title: Arabic NLP\nAbstract: A retrieval study.\nKeywords: nlp, search"
    )
    assert (
        build_text("Arabic NLP", "A retrieval study.", None)
        == "Title: Arabic NLP\nAbstract: A retrieval study.\nKeywords: "
    )


def test_schema_validation_accepts_expected_payloads():
    paper = PaperCreate(
        external_id="uuid-10",
        title="Arabic NLP Search",
        abstract="A multilingual retrieval study.",
    )
    idea = IdeaSubmit(
        title="New idea",
        abstract="Validate this idea",
        keywords="nlp, search",
    )
    response = ValidationResponse(is_novel=True, message="ok")

    assert paper.keywords is None
    assert idea.keywords == "nlp, search"
    assert response.similar_papers == []
