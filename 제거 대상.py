import json
import os
import re
import sys
import unicodedata
from difflib import SequenceMatcher
from pathlib import Path
from typing import Any
from urllib.error import HTTPError, URLError
from urllib.parse import urlparse
from urllib.request import Request, urlopen


API_URL = "https://api.openai.com/v1/responses"
SEARCH_MODEL = os.environ.get("OPENAI_SEARCH_MODEL", "gpt-6.3-astra")
DICTIONARY_PATH = Path(__file__).with_name("company_dictionary.json")
USER_PROFILES_PATH = Path(__file__).with_name("user_profiles.json")

START = "START"
END = "END"
NODE_EDGES = {START: "dictionary"}
NAMUWIKI_DOMAIN = "namu.wiki"
MIN_MATCH_SCORE = 0.62
AMBIGUITY_MARGIN = 0.08

UserProfiles = dict[str, dict[str, list[str]]]

_QUERY_STOP_WORDS = {
    "알려줘", "알려주세요", "알려주", "말해줘", "말해주세요", "보여줘",
    "찾아줘", "검색해줘", "뭐야", "뭔가", "인가요", "해주세요", "해줘",
    "좀", "정보", "대해", "대하여", "몇",
}
_PARTICLE_SUFFIXES = (
    "에서", "으로", "에게", "한테", "부터", "까지", "이라면", "라면",
    "은", "는", "이", "가", "을", "를", "의", "에", "로", "와", "과",
    "도", "야",
)
_SYNONYMS = {
    "스펙": "사양",
    "spec": "사양",
    "specs": "사양",
    "규격": "사양",
    "제원": "사양",
    "램": "메모리",
    "ram": "메모리",
    "기가": "gb",
    "기가바이트": "gb",
}


def _normalize(text: str) -> str:
    normalized = unicodedata.normalize("NFKC", text).casefold()
    return re.sub(r"[\W_]+", "", normalized)


def _query_terms(text: str) -> set[str]:
    tokens = re.findall(r"[a-z]+|\d+|[가-힣]+", unicodedata.normalize("NFKC", text).casefold())
    terms = set()
    for token in tokens:
        for suffix in _PARTICLE_SUFFIXES:
            if len(token) > len(suffix) + 1 and token.endswith(suffix):
                token = token[:-len(suffix)]
                break
        if token in _QUERY_STOP_WORDS:
            continue
        terms.add(_SYNONYMS.get(token, token))
    return terms


def _term_matches(query_term: str, document_terms: set[str]) -> bool:
    for document_term in document_terms:
        if query_term == document_term:
            return True
        if len(query_term) >= 3 and query_term in document_term:
            return True
        if len(query_term) >= 4 and SequenceMatcher(None, query_term, document_term).ratio() >= 0.88:
            return True
    return False


def _term_coverage(query_terms: set[str], document_terms: set[str]) -> float:
    if not query_terms:
        return 0.0
    matched_terms = sum(_term_matches(term, document_terms) for term in query_terms)
    return matched_terms / len(query_terms)


def load_dictionary() -> list[dict[str, Any]]:
    try:
        data = json.loads(DICTIONARY_PATH.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as error:
        raise RuntimeError(f"Could not read the local dictionary: {error}") from error

    if not isinstance(data, dict) or not isinstance(data.get("entries"), list):
        raise RuntimeError("The dictionary must contain an 'entries' list.")

    entries = data["entries"]
    for index, entry in enumerate(entries):
        if not isinstance(entry, dict):
            raise RuntimeError(f"Dictionary entry {index + 1} must be an object.")
        if not isinstance(entry.get("term"), str) or not isinstance(entry.get("definition"), str):
            raise RuntimeError(f"Dictionary entry {index + 1} needs a term and definition.")
        aliases = entry.get("aliases", [])
        if not isinstance(aliases, list) or not all(isinstance(alias, str) for alias in aliases):
            raise RuntimeError(f"Dictionary entry {index + 1} aliases must be a list of strings.")
    return entries


def rank_dictionary(
    query: str,
    entries: list[dict[str, Any]],
    user_phrases: dict[str, list[str]] | None = None,
) -> list[tuple[dict[str, Any], float]]:
    normalized_query = _normalize(query)
    query_terms = _query_terms(query)
    ranked = []
    user_phrases = user_phrases or {}

    for entry in entries:
        labels = [entry["term"], *entry.get("aliases", [])]
        normalized_labels = [_normalize(label) for label in labels]
        if normalized_query and normalized_query in normalized_labels:
            ranked.append((entry, 1.0))
            continue
        if any(
            len(label) >= 5 and label in normalized_query
            for label in normalized_labels
            if label
        ):
            ranked.append((entry, 0.95))
            continue

        label_terms = _query_terms(" ".join(labels))
        document_terms = _query_terms(entry.get("definition", ""))
        label_coverage = _term_coverage(query_terms, label_terms)
        document_coverage = _term_coverage(query_terms, document_terms)
        score = 0.8 * document_coverage + 0.2 * label_coverage

        normalized_entry_term = _normalize(entry["term"])
        for phrase, target_terms in user_phrases.items():
            if normalized_entry_term not in {_normalize(term) for term in target_terms}:
                continue
            if normalized_query and normalized_query == _normalize(phrase):
                score = 1.0
                break
            phrase_terms = _query_terms(phrase)
            phrase_coverage = _term_coverage(query_terms, phrase_terms)
            query_coverage = _term_coverage(phrase_terms, query_terms)
            score = max(score, 0.8 * phrase_coverage + 0.2 * query_coverage)

        ranked.append((entry, score))

    ranked.sort(key=lambda item: (-item[1], item[0]["term"]))
    return ranked


def search_dictionary(
    query: str,
    entries: list[dict[str, Any]],
    user_phrases: dict[str, list[str]] | None = None,
) -> list[dict[str, Any]]:
    return [
        entry
        for entry, score in rank_dictionary(query, entries, user_phrases)
        if score >= MIN_MATCH_SCORE
    ]


def load_user_profiles(profile_path: Path | None = None) -> UserProfiles:
    path = profile_path or USER_PROFILES_PATH
    if not path.exists():
        return {}
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as error:
        raise RuntimeError(f"Could not read user profiles: {error}") from error

    users = data.get("users") if isinstance(data, dict) and data.get("version") == 1 else None
    if not isinstance(users, dict):
        raise RuntimeError("User profiles must contain version 1 and a 'users' object.")
    for user_id, phrases in users.items():
        if not isinstance(user_id, str) or not isinstance(phrases, dict):
            raise RuntimeError("Each user profile must map an ID to a phrase object.")
        for phrase, terms in phrases.items():
            if (
                not isinstance(phrase, str)
                or not phrase.strip()
                or not isinstance(terms, list)
                or not all(isinstance(term, str) and term for term in terms)
            ):
                raise RuntimeError("Each learned phrase must map to a list of dictionary terms.")
    return users


def save_user_profiles(
    user_profiles: UserProfiles,
    profile_path: Path | None = None,
) -> None:
    path = profile_path or USER_PROFILES_PATH
    data = {"version": 1, "users": user_profiles}
    temporary_path = path.with_name(f".{path.name}.tmp")
    try:
        temporary_path.write_text(
            json.dumps(data, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
        temporary_path.replace(path)
    except OSError as error:
        raise RuntimeError(f"Could not save user profiles: {error}") from error


def learn_user_phrase(
    user_profiles: UserProfiles,
    user_id: str,
    phrase: str,
    dictionary_term: str,
) -> None:
    if not user_id.strip() or not phrase.strip():
        raise ValueError("A user ID and a non-empty phrase are required to learn a mapping.")
    phrases = user_profiles.setdefault(user_id.strip(), {})
    targets = phrases.setdefault(phrase.strip(), [])
    if dictionary_term not in targets:
        targets.append(dictionary_term)


def _request_web_search(
    query: str,
    api_key: str,
    allowed_domains: list[str] | None,
) -> dict[str, Any]:
    if allowed_domains:
        source_rule = f"Search only these domains: {', '.join(allowed_domains)}."
    else:
        source_rule = "Search the public web and cross-check at least two different source hosts."

    prompt = (
        "Use the web search tool for this request. Do not answer from memory. "
        f"{source_rule} Only mark the answer sufficient when a search result directly "
        "supports it. Start with exactly one status line: "
        "'EVIDENCE: SUFFICIENT' or 'EVIDENCE: INSUFFICIENT'. "
        "For a sufficient answer, give a concise answer and cite the sources inline. "
        "For an insufficient answer, do not guess. "
        f"\n\nQuestion: {query}"
    )
    web_search: dict[str, Any] = {"type": "web_search", "search_context_size": "medium"}
    if allowed_domains:
        web_search["filters"] = {"allowed_domains": allowed_domains}

    payload = json.dumps(
        {
            "model": SEARCH_MODEL,
            "tools": [web_search],
            "tool_choice": "required",
            "include": ["web_search_call.action.sources"],
            "input": prompt,
        }
    ).encode("utf-8")
    request = Request(
        API_URL,
        data=payload,
        headers={
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json",
        },
        method="POST",
    )

    try:
        with urlopen(request, timeout=90) as response:
            result = json.loads(response.read().decode("utf-8"))
    except HTTPError as error:
        details = error.read().decode("utf-8", errors="replace")
        raise RuntimeError(f"OpenAI API returned HTTP {error.code}: {details}") from error
    except URLError as error:
        raise RuntimeError(f"Could not connect to the OpenAI API: {error.reason}") from error
    except TimeoutError as error:
        raise RuntimeError("The OpenAI web search request timed out after 90 seconds.") from error
    except json.JSONDecodeError as error:
        raise RuntimeError("The OpenAI API returned invalid JSON.") from error

    return _extract_search_result(result)


def _extract_search_result(response: dict[str, Any]) -> dict[str, Any]:
    if response.get("status") not in (None, "completed"):
        raise RuntimeError(f"OpenAI web search ended with status: {response.get('status')}")

    text_parts = []
    sources: dict[str, dict[str, str]] = {}

    def add_source(source: Any) -> None:
        if not isinstance(source, dict):
            return
        url = source.get("url")
        if isinstance(url, str) and url:
            sources[url] = {"url": url, "title": str(source.get("title") or url)}

    output = response.get("output")
    if not isinstance(output, list):
        raise RuntimeError("The OpenAI API returned no search result items.")

    for item in output:
        if not isinstance(item, dict):
            continue
        if item.get("type") == "web_search_call":
            action = item.get("action", {})
            if isinstance(action, dict):
                for source in action.get("sources", []):
                    add_source(source)
        elif item.get("type") == "message":
            for part in item.get("content", []):
                if not isinstance(part, dict):
                    continue
                if part.get("type") == "output_text" and isinstance(part.get("text"), str):
                    text_parts.append(part["text"])
                for annotation in part.get("annotations", []):
                    if isinstance(annotation, dict) and annotation.get("type") == "url_citation":
                        add_source(annotation)

    return {"text": "\n".join(text_parts).strip(), "sources": list(sources.values())}


def _source_host(url: str) -> str:
    host = (urlparse(url).hostname or "").casefold()
    return host[4:] if host.startswith("www.") else host


def _has_sufficient_evidence(
    result: dict[str, Any],
    required_domain: str | None = None,
    minimum_hosts: int = 1,
) -> bool:
    first_line = result["text"].splitlines()[0].strip() if result["text"] else ""
    if first_line != "EVIDENCE: SUFFICIENT":
        return False

    hosts = {_source_host(source["url"]) for source in result["sources"]}
    hosts.discard("")
    if required_domain:
        return any(host == required_domain or host.endswith(f".{required_domain}") for host in hosts)
    return len(hosts) >= minimum_hosts


def _format_search_result(result: dict[str, Any], source_label: str) -> str:
    lines = result["text"].splitlines()
    answer = "\n".join(lines[1:]).strip()
    source_lines = [
        f"- {source['title']}: {source['url']}"
        for source in result["sources"]
    ]
    if source_lines:
        answer = f"{answer}\n\nSources:\n" + "\n".join(source_lines)
    return f"[{source_label}]\n{answer}"


def dictionary_node(state: dict[str, Any]) -> None:
    user_phrases = state.get("user_phrases", {})
    ranked = rank_dictionary(state["query"], state["entries"], user_phrases)
    candidates = [
        (entry, score)
        for entry, score in ranked
        if score >= MIN_MATCH_SCORE
    ]
    if not candidates:
        state["dictionary_status"] = "missing"
        state["match_score"] = ranked[0][1] if ranked else 0.0
        return

    top_score = candidates[0][1]
    top_candidates = [
        (entry, score)
        for entry, score in candidates
        if top_score - score <= AMBIGUITY_MARGIN
    ]
    state["match_score"] = top_score

    if len(top_candidates) > 1:
        displayed_candidates = top_candidates[:5]
        terms = ", ".join(
            f"{entry['term']} ({score:.0%})"
            for entry, score in displayed_candidates
        )
        remaining = len(top_candidates) - len(displayed_candidates)
        if remaining:
            terms += f", 그 외 {remaining}개"
        state["answer"] = (
            "비슷한 항목이 여러 개라 하나를 확정하지 않았습니다. "
            f"후보별 검색 일치 점수(정답 확률 아님): {terms}. "
            "대상이나 조건을 더 구체적으로 질문해 주세요."
        )
        state["dictionary_status"] = "ambiguous"
        return

    entry, score = top_candidates[0]
    state["matched_term"] = entry["term"]
    state["answer"] = (
        f"[내부 사전: {entry.get('source', '출처 미기재')} | "
        f"검색 일치 점수: {score:.0%} (정답 확률 아님)]\n"
        f"{entry['definition']}\n"
        f"기준일: {entry.get('updated_at', '미기재')}"
    )
    state["dictionary_status"] = "found"


def route_after_dictionary(state: dict[str, Any]) -> str:
    if state["dictionary_status"] != "missing":
        return END
    return "external_consent"


def external_consent_node(state: dict[str, Any]) -> None:
    if not state["api_key"]:
        state["answer"] = (
            "내부 사전에서 찾지 못했고 OPENAI_API_KEY도 설정되지 않아 "
            "외부 검색을 할 수 없습니다."
        )
        return

    if state.get("external_search_allowed"):
        return

    print(
        "사전에 없습니다. 질문을 OpenAI 웹 검색에 보내 나무위키를 검색하고, "
        "근거가 부족하면 일반 웹도 검색합니다. API 사용료가 발생할 수 있습니다."
    )
    try:
        consent = input("외부 검색을 진행할까요? (y/N): ").strip().casefold()
    except EOFError:
        consent = ""
    state["external_search_allowed"] = consent in {"y", "yes"}
    if not state["external_search_allowed"]:
        state["answer"] = "외부 검색을 취소했습니다. 내부 사전에서는 일치하는 항목을 찾지 못했습니다."


def route_after_consent(state: dict[str, Any]) -> str:
    return "namuwiki_search" if state["external_search_allowed"] else END


def namuwiki_search_node(state: dict[str, Any]) -> None:
    result = _request_web_search(state["query"], state["api_key"], [NAMUWIKI_DOMAIN])
    state["namuwiki_result"] = result
    if _has_sufficient_evidence(result, required_domain=NAMUWIKI_DOMAIN):
        state["answer"] = _format_search_result(result, "나무위키 검색 (위키 자료)")


def route_after_namuwiki_search(state: dict[str, Any]) -> str:
    return END if state.get("answer") else "gpt_web_search"


def gpt_web_search_node(state: dict[str, Any]) -> None:
    result = _request_web_search(state["query"], state["api_key"], None)
    if _has_sufficient_evidence(result, minimum_hosts=2):
        state["answer"] = _format_search_result(result, "GPT 웹 검색 (서로 다른 출처 2곳 이상)")
    else:
        state["answer"] = (
            "내부 사전과 나무위키에서 답을 찾지 못했고, 일반 웹 검색에서도 "
            "충분한 근거(서로 다른 출처 2곳 이상)를 확인하지 못했습니다."
        )
        if result["sources"]:
            state["answer"] += "\n\n확인된 출처:\n" + "\n".join(
                f"- {source['title']}: {source['url']}" for source in result["sources"]
            )


def run_graph(
    query: str,
    api_key: str | None,
    entries: list[dict[str, Any]],
    user_id: str | None = None,
    user_profiles: UserProfiles | None = None,
) -> dict[str, Any]:
    state: dict[str, Any] = {
        "query": query,
        "api_key": api_key,
        "entries": entries,
        "user_phrases": (user_profiles or {}).get(user_id or "", {}),
        "external_search_allowed": False,
        "dictionary_status": "pending",
        "answer": "",
    }
    node = START

    while node != END:
        if node == START:
            node = NODE_EDGES[START]
        elif node == "dictionary":
            dictionary_node(state)
            node = route_after_dictionary(state)
        elif node == "external_consent":
            external_consent_node(state)
            node = route_after_consent(state)
        elif node == "namuwiki_search":
            namuwiki_search_node(state)
            node = route_after_namuwiki_search(state)
        elif node == "gpt_web_search":
            gpt_web_search_node(state)
            node = END
        else:
            raise RuntimeError(f"Unknown graph node: {node}")

    return state


def main() -> int:
    entries = load_dictionary()
    user_profiles = load_user_profiles()
    print(f"Dictionary-first search agent ({SEARCH_MODEL}). Type 'exit' or 'quit' to stop.")
    print("사용자 ID는 개인별 표현 프로필을 선택하는 용도이며 로그인 인증은 아닙니다.")
    try:
        user_id = input("사용자 ID (비워 두면 개인별 학습 없이 실행): ").strip()
    except EOFError:
        print()
        return 0
    if user_id:
        print("질문 표현은 저장 동의 후 이 컴퓨터의 사용자 프로필에만 기록됩니다.")

    while True:
        try:
            query = input("\n질문: ").strip()
        except EOFError:
            print()
            return 0
        if query.casefold() in {"exit", "quit"}:
            return 0
        if not query:
            continue

        result = run_graph(
            query,
            os.environ.get("OPENAI_API_KEY"),
            entries,
            user_id,
            user_profiles,
        )
        print(f"\n{result['answer']}")
        if user_id and result["dictionary_status"] == "found":
            try:
                consent = input(
                    "답변이 맞았고, 질문 표현을 이 ID의 로컬 프로필에 저장해 "
                    "다음 검색에 사용해도 될까요? (y/N): "
                ).strip().casefold()
            except EOFError:
                consent = ""
            if consent in {"y", "yes"}:
                learn_user_phrase(
                    user_profiles,
                    user_id,
                    query,
                    result["matched_term"],
                )
                save_user_profiles(user_profiles)
                print("질문 표현을 이 사용자 ID의 로컬 프로필에 저장했습니다.")


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except RuntimeError as error:
        print(f"Error: {error}", file=sys.stderr)
        raise SystemExit(1) from error
