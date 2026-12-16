import unittest
import os
import sys
import json
import tempfile

# Ensure pipeline_v2 modules are discoverable
BASE_DIR = os.path.realpath(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(BASE_DIR, "pipeline_v2"))

from shared import _cache_key, load_dialogue_graph
from step7_segmentation import segment_by_speaker_density

class TestSanityCheckFramework(unittest.TestCase):
    
    def test_cache_key_determinism(self):
        """Test that identical API requests yield the same deterministic hash."""
        key1 = _cache_key("gpt-5.4-mini", "system", "user_text", 100)
        key2 = _cache_key("gpt-5.4-mini", "system", "user_text", 100)
        self.assertEqual(key1, key2, "Cache keys should be deterministic")
        
        key3 = _cache_key("gpt-5.4-mini", "system", "user_text_diff", 100)
        self.assertNotEqual(key1, key3, "Different inputs should yield different keys")

    def test_load_dialogue_graph(self):
        """Test loading a mocked dialogue graph and building adjacency lists."""
        mock_graph = {
            "metadata": {"version": "1.0"},
            "events": [{"id": "e1"}, {"id": "e2"}],
            "causal_links": [
                {"cause": "e1", "effect": "e2", "reason": "Test reason"}
            ]
        }
        
        with tempfile.NamedTemporaryFile(mode='w', delete=False, suffix='.json') as tmp:
            json.dump(mock_graph, tmp)
            tmp_path = tmp.name
            
        try:
            dg, adj = load_dialogue_graph(tmp_path)
            self.assertEqual(len(dg["events"]), 2)
            self.assertIn("e1", adj)
            self.assertIn("e2", adj["e1"])
        finally:
            os.remove(tmp_path)

    def test_segment_by_speaker_density(self):
        """Test the speaker density segmenter on a small mock transcript."""
        # Create a mock transcript with 40 turns.
        # First 20 turns alternate speakers (density > 1)
        # Next 20 turns are a single speaker monologue (density = 1)
        
        turns = []
        for i in range(20):
            speaker = "MATT" if i % 2 == 0 else "LAURA"
            turns.append({"NAMES": [speaker], "UTTERANCES": ["Hi"]})
            
        for i in range(20, 40):
            turns.append({"NAMES": ["MATT"], "UTTERANCES": ["Monologue"]})
            
        transcript = {"TURNS": turns}
        
        # Using window=15, min_speakers=2
        # It should easily find a boundary in the monologue section
        boundaries = segment_by_speaker_density(transcript, window_size=15, min_speakers=2)
        
        self.assertIn(0, boundaries, "Must include start boundary")
        self.assertIn(40, boundaries, "Must include end boundary")
        
        # There should be at least one internal boundary representing the monologue
        internal_bounds = [b for b in boundaries if b != 0 and b != 40]
        self.assertTrue(len(internal_bounds) > 0, "Failed to detect monologue scene transition")
        
        # The internal boundary should be roughly where the monologue is (after turn 20)
        self.assertTrue(all(b >= 15 for b in internal_bounds), "Boundary detected too early")

if __name__ == '__main__':
    unittest.main()
