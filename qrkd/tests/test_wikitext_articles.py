import unittest

from qrkd.wikitext_articles import articles


class WikiTextBoundaryTests(unittest.TestCase):
    def test_table_legend_and_subheading_stay_inside_the_article(self):
        rows = ["", " = Article one = \n", "", " = = Standings = = \n", "",
                "Key : Pld\n", " = Played , W = \n", "Wins , L\n", "",
                " = Table variable = \n", "nonempty continuation\n", "",
                " = Article two = \n", "", "body\n"]
        first, second = articles(rows)
        self.assertEqual((first.first_row, first.last_row), (2, 12))
        self.assertIn(" = Played , W = \n", first.text)
        self.assertIn(" = Table variable = \n", first.text)
        self.assertEqual((second.first_row, second.last_row, second.heading), (13, 15, "Article two"))
        self.assertEqual(first.text + second.text, "".join(x if x.endswith("\n") else x+"\n" for x in rows[1:]))

    def test_rejects_dropped_nonempty_preamble(self):
        with self.assertRaisesRegex(ValueError, "preamble"):
            list(articles(["unrecognized start", "", " = Actual title = \n", "", "body"]))
