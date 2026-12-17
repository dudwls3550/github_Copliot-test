import runpy
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory


_AGENT = runpy.run_path(
    str(Path(__file__).with_name("제거 대상.py")),
    run_name="matching_tests",
)
dictionary_node = _AGENT["dictionary_node"]
learn_user_phrase = _AGENT["learn_user_phrase"]
load_user_profiles = _AGENT["load_user_profiles"]
rank_dictionary = _AGENT["rank_dictionary"]
save_user_profiles = _AGENT["save_user_profiles"]
search_dictionary = _AGENT["search_dictionary"]


def _entry(term, definition, aliases=None):
    return {
        "term": term,
        "aliases": aliases or [],
        "definition": definition,
        "source": "test fixture",
    }


class DictionaryMatchingTests(unittest.TestCase):
    def test_exact_alias_scores_one(self):
        entries = [_entry("Device A", "노트북 메모리 16GB", ["AST-0001"])]

        ranked = rank_dictionary("AST-0001", entries)

        self.assertEqual(ranked, [(entries[0], 1.0)])

    def test_alias_inside_a_full_question_remains_a_strong_match(self):
        entries = [_entry("Device A", "노트북 메모리 16GB", ["AST-0001"])]

        ranked = rank_dictionary("AST-0001 위치 알려줘", entries)

        self.assertEqual(ranked, [(entries[0], 0.95)])

    def test_synonym_and_korean_particles_find_definition(self):
        entries = [
            _entry("Device A", "유형: 노트북; 사양: 메모리 16GB")
        ]
        state = {
            "query": "노트북의 스펙은 알려줘",
            "entries": entries,
            "user_phrases": {},
        }

        dictionary_node(state)

        self.assertEqual(state["dictionary_status"], "found")
        self.assertIn("16GB", state["answer"])
        self.assertGreaterEqual(state["match_score"], 0.62)

    def test_synonyms_and_capacity_select_the_matching_device(self):
        entries = [
            _entry("Device A", "유형: 노트북; 사양: 메모리 16GB"),
            _entry("Device B", "유형: 노트북; 사양: 메모리 8GB"),
        ]
        state = {
            "query": "노트북 램 16기가 알려줘",
            "entries": entries,
            "user_phrases": {},
        }

        dictionary_node(state)

        self.assertEqual(state["dictionary_status"], "found")
        self.assertEqual(state["matched_term"], "Device A")

    def test_similar_top_candidates_are_reported_ambiguous(self):
        entries = [
            _entry("Device A", "유형: 노트북; 사양: 메모리 16GB"),
            _entry("Device B", "유형: 노트북; 사양: 메모리 8GB"),
        ]
        state = {
            "query": "노트북 스펙 알려줘",
            "entries": entries,
            "user_phrases": {},
        }

        dictionary_node(state)

        self.assertEqual(state["dictionary_status"], "ambiguous")
        self.assertIn("구체적으로", state["answer"])

    def test_user_phrase_can_disambiguate_for_that_user(self):
        entries = [
            _entry("Device A", "유형: 노트북; 사양: 메모리 16GB"),
            _entry("Device B", "유형: 노트북; 사양: 메모리 8GB"),
        ]
        state = {
            "query": "노트북 스펙 알려줘",
            "entries": entries,
            "user_phrases": {"노트북 스펙 알려줘": ["Device B"]},
        }

        dictionary_node(state)

        self.assertEqual(state["dictionary_status"], "found")
        self.assertEqual(state["matched_term"], "Device B")

    def test_user_profiles_are_scoped_to_the_selected_id(self):
        entries = [
            _entry("Device A", "유형: 노트북; 사양: 메모리 16GB"),
            _entry("Device B", "유형: 노트북; 사양: 메모리 8GB"),
        ]
        profiles = {
            "user-1": {"노트북 스펙 알려줘": ["Device B"]}
        }

        result = _AGENT["run_graph"](
            "노트북 스펙 알려줘",
            None,
            entries,
            "user-2",
            profiles,
        )

        self.assertEqual(result["dictionary_status"], "ambiguous")

    def test_conflicting_user_mappings_remain_ambiguous(self):
        entries = [
            _entry("Device A", "유형: 노트북; 사양: 메모리 16GB"),
            _entry("Device B", "유형: 노트북; 사양: 메모리 8GB"),
        ]
        state = {
            "query": "노트북 스펙 알려줘",
            "entries": entries,
            "user_phrases": {
                "노트북 스펙 알려줘": ["Device A", "Device B"]
            },
        }

        dictionary_node(state)

        self.assertEqual(state["dictionary_status"], "ambiguous")

    def test_unrelated_query_is_not_accepted(self):
        entries = [_entry("Device A", "유형: 노트북; 사양: 메모리 16GB")]

        self.assertEqual(search_dictionary("화성 대기 성분", entries), [])

    def test_user_phrase_profile_round_trips_locally(self):
        with TemporaryDirectory() as temporary_directory:
            profile_path = Path(temporary_directory) / "user_profiles.json"
            profiles = {}
            learn_user_phrase(
                profiles,
                "user-1",
                "노트북 스펙 알려줘",
                "Device A",
            )

            save_user_profiles(profiles, profile_path)

            self.assertEqual(load_user_profiles(profile_path), profiles)


if __name__ == "__main__":
    unittest.main()
