import unittest
from source_tables import plan_evidence, plan_checks


class PlanEvidenceTests(unittest.TestCase):
    header = 'Structure Type Station Rim Elev. (ft) Invert In (ft) Invert Out (ft)'
    rates = [dict(id='4.10', unit='EA', description='Manhole, 72-inch dia., depth ≤ 8 ft')]

    def test_structure_count_and_individual_excess(self):
        text = (self.header + ' X-1 inlet 0+00 90 — 82 X-2 inlet + manhole 0+50 90 82 80 '
                'X-3 junction manhole 0+60 89 — 84 All manholes are 6-foot inside diameter')
        plan = plan_evidence([text], 'spec.pdf')
        row, = plan_checks(plan, self.rates, [])
        self.assertEqual((row['count'], row['excess_ft']), (2, '2'))
        self.assertEqual(plan['structures'][0]['source'], 'spec.pdf p1')
        plan['structures'] *= 2
        self.assertEqual(plan_checks(plan, self.rates, []), [])

    def test_cross_page_unique_match(self):
        span = '• 18″ PVC from tank; invert at origin 80.10′, invert at end 79.60′'
        slope = '• 18″ PVC downstream, invert at outlet 80.10′, sloped at 2%'
        for pages, expected in [([span,slope], ['25.00']), ([span,slope,slope], []),
                                ([span,slope.replace('PVC','RCP')], []),
                                ([span,slope.replace('2%', '0%')], [])]:
            plan = plan_evidence(pages,'drawing.pdf')
            self.assertEqual([c['length_ft'] for c in plan_checks(plan, [], [])],expected)

    def test_invalid_manhole_suppresses_partial_aggregate(self):
        for outlet in ('90', '91'):
            text = (self.header + f' X-1 manhole 0+00 90 — 80 '
                    f'X-2 manhole 0+50 90 — {outlet} All manholes are 6-foot inside diameter')
            plan = plan_evidence([text], 'drawing.pdf')
            self.assertEqual(len(plan['structures']), 2)
            self.assertEqual(plan_checks(plan, self.rates, []), [])

    def test_surface_and_reach_units(self):
        plan = plan_evidence(['Ramp surface to be 8-inch asphalt'], 'roads.pdf')
        self.assertEqual(plan['specs'][0]['material'],'asphalt')
        references = [['A!1','Reach','From Node','To Node','Length (LF)','Diameter (in)'],
                      ['A!2','P1','A','B',8.2,12],['A!3','P2','B','C',4.3,12],
                      ['B!2','P1','A','D',20,12]]
        result, = plan_checks(plan, [], references)
        self.assertEqual(result['length_ft'],'12.5')

    def test_incomplete_or_duplicate_reaches_are_not_summed(self):
        header = ['A!1', 'Reach', 'From Node', 'To Node', 'Length (LF)', 'Diameter (in)']
        first = ['A!2', 'P1', 'A', 'B', 8.2, 12]
        for second in (['A!3', 'P1', 'B', 'C', 4.3, 12],
                       ['A!3', 'P2', 'B', 'C', None, 12],
                       ['A!3', 'P2', 'B', 'B', 4.3, 12],
                       ['A!3', 'P2', 'B', 'C', float('inf'), 12]):
            self.assertEqual(plan_checks(plan_evidence([], 'test.pdf'), [], [header, first, second]), [])
