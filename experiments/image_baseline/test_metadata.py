import csv
import tempfile
import unittest
from pathlib import Path
from metadata import read_metadata, summary, validate_partitions


class MetadataTests(unittest.TestCase):
    def write(self, directory, rows):
        path = Path(directory) / "data.csv"
        with path.open("w", newline="") as handle:
            writer = csv.writer(handle)
            writer.writerow(["image_name", "patient_id", "target"])
            writer.writerows(rows)
        return path

    def test_audit(self):
        with tempfile.TemporaryDirectory() as d:
            rows = read_metadata(self.write(d, [("a", "p1", 0), ("b", "p1", 1)]))
        self.assertEqual(summary(rows), {"images": 2, "patients": 1,
                         "negative": 1, "positive": 1, "positive_fraction": 0.5})

    def test_invalid_metadata(self):
        for rows in [[("a", "p1", 0), ("a", "p2", 1)], [("a", "", 0)],
                     [("../a", "p1", 0)], [("a", "p1", 2)], []]:
            with self.subTest(rows=rows), tempfile.TemporaryDirectory() as d:
                with self.assertRaises(ValueError):
                    read_metadata(self.write(d, rows))

    def test_patient_leakage(self):
        train = [{"image_name": "a", "patient_id": "p1", "target": "0"},
                 {"image_name": "b", "patient_id": "p2", "target": "1"}]
        val = [{"image_name": "c", "patient_id": "p1", "target": "0"},
               {"image_name": "d", "patient_id": "p3", "target": "1"}]
        with self.assertRaisesRegex(ValueError, "Patient overlap"):
            validate_partitions(train, val)
        val[0]["patient_id"] = "p4"
        validate_partitions(train, val)
        val[0]["image_name"] = "a"
        with self.assertRaisesRegex(ValueError, "Image overlap"):
            validate_partitions(train, val)


if __name__ == "__main__":
    unittest.main()
