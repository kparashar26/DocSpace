
from functools import lru_cache

from presidio_analyzer import AnalyzerEngine, Pattern, PatternRecognizer
from presidio_analyzer.nlp_engine import NlpEngineProvider
from presidio_anonymizer import AnonymizerEngine
from presidio_anonymizer.entities import OperatorConfig


class PIIService:
    """Detect and redact PII locally using Presidio and spaCy."""

    def __init__(self) -> None:
        # Use the locally installed English spaCy model.
        configuration = {
            "nlp_engine_name": "spacy",
            "models": [
                {
                    "lang_code": "en",
                    "model_name": "en_core_web_sm",
                }
            ],
        }

        provider = NlpEngineProvider(nlp_configuration=configuration)
        nlp_engine = provider.create_engine()

        self.analyzer = AnalyzerEngine(
            nlp_engine=nlp_engine,
            supported_languages=["en"],
        )
        self.anonymizer = AnonymizerEngine()

        self._register_indian_recognizers()

        # Replace each detected entity with a consistent placeholder.
        self.operators = {
            "DEFAULT": OperatorConfig(
                "replace",
                {"new_value": "[REDACTED]"},
            ),
            "PERSON": OperatorConfig(
                "replace",
                {"new_value": "[PERSON]"},
            ),
            "EMAIL_ADDRESS": OperatorConfig(
                "replace",
                {"new_value": "[EMAIL]"},
            ),
            "PHONE_NUMBER": OperatorConfig(
                "replace",
                {"new_value": "[PHONE]"},
            ),
            "IN_PHONE": OperatorConfig(
                "replace",
                {"new_value": "[PHONE]"},
            ),
            "IN_PAN": OperatorConfig(
                "replace",
                {"new_value": "[PAN]"},
            ),
            "IN_AADHAAR": OperatorConfig(
                "replace",
                {"new_value": "[AADHAAR]"},
            ),
            "CREDIT_CARD": OperatorConfig(
                "replace",
                {"new_value": "[CARD]"},
            ),
            "LOCATION": OperatorConfig(
                "replace",
                {"new_value": "[LOCATION]"},
            ),
        }

    def _register_indian_recognizers(self) -> None:
        """Register patterns for common Indian identity/contact values."""

        pan_recognizer = PatternRecognizer(
            supported_entity="IN_PAN",
            patterns=[
                Pattern(
                    name="indian_pan",
                    regex=r"\b[A-Z]{5}[0-9]{4}[A-Z]\b",
                    score=0.85,
                )
            ],
            context=[
                "PAN",
                "PAN number",
                "Permanent Account Number",
                "tax identification",
            ],
        )

        aadhaar_recognizer = PatternRecognizer(
            supported_entity="IN_AADHAAR",
            patterns=[
                Pattern(
                    name="indian_aadhaar",
                    regex=r"\b[2-9][0-9]{3}(?:[ -]?[0-9]{4}){2}\b",
                    score=0.65,
                )
            ],
            context=[
                "Aadhaar",
                "Aadhar",
                "UID",
                "Unique Identification",
                "Aadhaar number",
            ],
        )

        phone_recognizer = PatternRecognizer(
            supported_entity="IN_PHONE",
            patterns=[
                Pattern(
                    name="indian_mobile",
                    regex=r"(?<![0-9])(?:\+?91[\s-]?)?[6-9][0-9]{9}(?![0-9])",
                    score=0.65,
                )
            ],
            context=[
                "phone",
                "mobile",
                "contact",
                "call",
                "WhatsApp",
                "telephone",
            ],
        )

        self.analyzer.registry.add_recognizer(pan_recognizer)
        self.analyzer.registry.add_recognizer(aadhaar_recognizer)
        self.analyzer.registry.add_recognizer(phone_recognizer)

    def sanitize_text(self, text: str) -> str:
        """
        Return text with detected PII replaced by placeholders.

        This method deliberately does not return detected values.
        Errors are allowed to propagate so callers cannot silently
        continue processing unsanitized text.
        """
        if not text:
            return text

        results = self.analyzer.analyze(
    text=text,
    language="en",
    score_threshold=0.35,
    entities=[
        "PERSON",
        "EMAIL_ADDRESS",
        "PHONE_NUMBER",
        "IN_PHONE",
        "IN_PAN",
        "IN_AADHAAR",
        "CREDIT_CARD",
    ],
)

        if not results:
            return text

        anonymized = self.anonymizer.anonymize(
            text=text,
            analyzer_results=results,
            operators=self.operators,
        )

        return anonymized.text


@lru_cache(maxsize=1)
def get_pii_service() -> PIIService:
    """Create one PII service instance per Python process."""
    return PIIService()
