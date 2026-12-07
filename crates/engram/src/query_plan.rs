//! Deterministic, zero-LLM query planner for `engram` v2.
//! Extracts intent, seasons (including ranges), entities (preserving initials & accents),
//! role cues, and per-slot sub-queries so multi-entity / multi-season questions never starve.

use unicode_normalization::UnicodeNormalization;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum QueryIntent {
    PointLookup,
    MultiHopCompare,
    SetAggregate,
    RuleCompute,
    General,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RoleHint {
    Batter,
    Pitcher,
    Team,
    Game,
    Transaction,
    StatcastBatter,
    StatcastPitcher,
    Rule,
}

impl RoleHint {
    pub fn as_str(&self) -> &'static str {
        match self {
            Self::Batter => "batting",
            Self::Pitcher => "pitching",
            Self::Team => "team_summary",
            Self::Game => "game",
            Self::Transaction => "transaction",
            Self::StatcastBatter => "statcast_batter",
            Self::StatcastPitcher => "statcast_pitcher",
            Self::Rule => "cba_rule",
        }
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SubQuery {
    pub entity: Option<String>,
    pub season: Option<u16>,
    pub role: Option<RoleHint>,
    pub query: String,
}

#[derive(Clone, Debug)]
pub struct QueryPlan {
    pub raw: String,
    pub intent: QueryIntent,
    pub seasons: Vec<u16>,
    pub entities: Vec<String>,
    pub role_hint: Option<RoleHint>,
    pub metric_hint: Option<String>,
    pub date_iso: Option<String>,
    pub sub_queries: Vec<SubQuery>,
}

pub fn fold_ascii(s: &str) -> String {
    s.nfkd()
        .filter(|c| !unicode_normalization::char::is_combining_mark(*c))
        .flat_map(|c| c.to_lowercase())
        .collect::<String>()
        .split_whitespace()
        .collect::<Vec<_>>()
        .join(" ")
}

pub fn plan_query(q: &str) -> QueryPlan {
    let lower = q.to_ascii_lowercase();
    let seasons = extract_seasons_and_ranges(q);
    let date_iso = extract_month_day_year(q);
    let role_hint = detect_role(&lower);
    let metric_hint = detect_metric(&lower, role_hint);
    let entities = extract_entities(q);

    let is_compare = lower.contains("who had more")
        || lower.contains("which player")
        || lower.contains("compare ")
        || (entities.len() >= 2 && lower.contains(" or ") && role_hint != Some(RoleHint::Game));
    let is_multi_season = seasons.len() >= 2
        && (lower.contains("in total") || lower.contains("combined") || lower.contains("from ") || lower.contains("through "));
    let is_aggregate = lower.contains("who led")
        || lower.contains("leader")
        || lower.contains("most ")
        || lower.contains("highest ")
        || lower.contains("top ")
        || lower.contains("total ") && !is_multi_season;
    let is_rule = lower.contains("cba")
        || lower.contains("super two")
        || lower.contains("service time")
        || lower.contains("arbitration")
        || lower.contains("luxury tax")
        || lower.contains("competitive balance tax")
        || lower.contains("option year")
        || lower.contains("rule 5")
        || lower.contains("minimum salary");

    let intent = if is_rule {
        QueryIntent::RuleCompute
    } else if is_compare || is_multi_season {
        QueryIntent::MultiHopCompare
    } else if is_aggregate {
        QueryIntent::SetAggregate
    } else if !seasons.is_empty() || !entities.is_empty() || date_iso.is_some() {
        QueryIntent::PointLookup
    } else {
        QueryIntent::General
    };

    let mut sub_queries = Vec::new();
    if is_compare && entities.len() >= 2 {
        let yr = seasons.first().copied();
        for ent in &entities {
            let sq = match yr {
                Some(y) => format!("{ent} {y} {}", metric_hint.as_deref().unwrap_or("")),
                None => format!("{ent} {q}"),
            };
            sub_queries.push(SubQuery {
                entity: Some(ent.clone()),
                season: yr,
                role: role_hint,
                query: sq.trim().to_string(),
            });
        }
    } else if is_multi_season && !entities.is_empty() && seasons.len() <= 10 {
        let ent = entities[0].clone();
        for &yr in &seasons {
            sub_queries.push(SubQuery {
                entity: Some(ent.clone()),
                season: Some(yr),
                role: role_hint,
                query: format!("{ent} {yr} {}", metric_hint.as_deref().unwrap_or("")).trim().to_string(),
            });
        }
    } else if role_hint == Some(RoleHint::Game) && entities.len() >= 2 {
        let yr = seasons.first().copied();
        let dt_str = date_iso.as_deref().unwrap_or("");
        sub_queries.push(SubQuery {
            entity: Some(format!("{} at {}", entities[0], entities[1])),
            season: yr,
            role: role_hint,
            query: format!("{} {} {}", entities[0], entities[1], dt_str).trim().to_string(),
        });
    } else if role_hint == Some(RoleHint::Transaction) && entities.len() >= 2 {
        // Prefer the player (last entity in "did Team release Player?") while keeping team in query text.
        let yr = seasons.first().copied();
        let player = entities.last().cloned();
        sub_queries.push(SubQuery {
            entity: player,
            season: yr,
            role: role_hint,
            query: q.to_string(),
        });
    } else {
        sub_queries.push(SubQuery {
            entity: entities.first().cloned(),
            season: seasons.first().copied(),
            role: role_hint,
            query: q.to_string(),
        });
    }

    QueryPlan {
        raw: q.to_string(),
        intent,
        seasons,
        entities,
        role_hint,
        metric_hint,
        date_iso,
        sub_queries,
    }
}

fn detect_role(lower: &str) -> Option<RoleHint> {
    if lower.contains("exit velocity") || lower.contains("hardest-hit") || lower.contains("launch speed") {
        return Some(RoleHint::StatcastBatter);
    }
    if lower.contains("fastball velocity") || lower.contains("release speed") || lower.contains("spin rate") {
        return Some(RoleHint::StatcastPitcher);
    }
    if lower.contains("as a pitcher") || lower.contains("home runs allowed") || lower.contains(" era ") || lower.contains(" whip ") || lower.contains("allow as a pitcher") || lower.contains("record as a pitcher") || lower.contains("issue as a pitcher") {
        return Some(RoleHint::Pitcher);
    }
    if lower.contains("final score of the") || (lower.contains(" at ") && lower.contains("game on")) {
        return Some(RoleHint::Game);
    }
    if lower.contains("designate ") || lower.contains("option ") || lower.contains("free agent") || lower.contains("release ") || lower.contains("claim ") && lower.contains("waivers") {
        return Some(RoleHint::Transaction);
    }
    if lower.contains("who led the") || (lower.contains("win in ") && lower.contains("games did the")) {
        return Some(RoleHint::Team);
    }
    if lower.contains("cba") || lower.contains("super two") || lower.contains("minimum salary") || lower.contains("luxury tax") {
        return Some(RoleHint::Rule);
    }
    if lower.contains("home runs") || lower.contains("hits") || lower.contains("runs batted in") || lower.contains("stolen bases") || lower.contains("doubles") || lower.contains("walks") || lower.contains("strikeouts") || lower.contains("runs scored") {
        return Some(RoleHint::Batter);
    }
    None
}

fn detect_metric(lower: &str, role: Option<RoleHint>) -> Option<String> {
    if lower.contains("home runs allowed") {
        Some("p_hr".into())
    } else if lower.contains("home runs") {
        Some("hr".into())
    } else if lower.contains("runs batted in") || lower.contains(" rbi") {
        Some("rbi".into())
    } else if lower.contains("stolen bases") {
        Some("sb".into())
    } else if lower.contains("doubles") {
        Some("doubles".into())
    } else if lower.contains("runs scored") {
        Some("r".into())
    } else if lower.contains("hits") {
        Some("h".into())
    } else if lower.contains("walks") {
        Some(if role == Some(RoleHint::Pitcher) { "p_bb" } else { "bb" }.into())
    } else if lower.contains("strikeouts") {
        Some(if role == Some(RoleHint::Pitcher) { "p_so" } else { "so" }.into())
    } else if role == Some(RoleHint::Team) && lower.contains("win") {
        Some("wins".into())
    } else {
        None
    }
}

fn extract_seasons_and_ranges(q: &str) -> Vec<u16> {
    let mut years = Vec::new();
    let tokens: Vec<&str> = q
        .split(|c: char| !c.is_ascii_alphanumeric())
        .filter(|s| !s.is_empty())
        .collect();
    for tok in &tokens {
        if tok.len() == 4 && tok.bytes().all(|b| b.is_ascii_digit()) {
            if let Ok(y) = tok.parse::<u16>() {
                if (1871..=2030).contains(&y) && !years.contains(&y) {
                    years.push(y);
                }
            }
        }
    }
    let lower = q.to_ascii_lowercase();
    if years.len() == 2 && (lower.contains(" through ") || lower.contains(" to ") || lower.contains("-")) {
        let (a, b) = (years[0], years[1]);
        if a < b && (b - a) <= 10 {
            return (a..=b).collect();
        }
    }
    years
}

const MONTHS: [&str; 12] = [
    "january", "february", "march", "april", "may", "june",
    "july", "august", "september", "october", "november", "december",
];

fn extract_month_day_year(q: &str) -> Option<String> {
    let words: Vec<&str> = q.split_whitespace().collect();
    for w in words.windows(3) {
        let m_low = w[0].trim_matches(|c: char| !c.is_alphabetic()).to_ascii_lowercase();
        if let Some(mi) = MONTHS.iter().position(|&m| m == m_low) {
            let day_s = w[1].trim_matches(|c: char| !c.is_ascii_digit());
            let yr_s = w[2].trim_matches(|c: char| !c.is_ascii_digit());
            if let (Ok(day), Ok(yr)) = (day_s.parse::<u32>(), yr_s.parse::<u32>()) {
                if (1..=31).contains(&day) && (1871..=2030).contains(&yr) {
                    return Some(format!("{yr:04}-{:02}-{day:02}", mi + 1));
                }
            }
        }
    }
    None
}

fn is_stop_cap(w: &str) -> bool {
    matches!(
        w,
        "In" | "How" | "What" | "Who" | "On" | "When" | "Where" | "Which" | "Give"
            | "MLB" | "Statcast" | "The" | "A" | "An" | "Regular" | "January"
            | "February" | "March" | "April" | "May" | "June" | "July" | "August"
            | "September" | "October" | "November" | "December"
    )
}

/// Extract multi-word capitalized entity spans (preserving initials like `J. D. Drew` and accents).
pub fn extract_entities(q: &str) -> Vec<String> {
    let mut entities = Vec::new();
    let mut cur: Vec<String> = Vec::new();
    for raw_tok in q.split_whitespace() {
        // Strip leading/trailing punctuation except internal dots on initials
        let tok = raw_tok
            .trim_start_matches(|c: char| !c.is_alphanumeric())
            .trim_end_matches(|c: char| !c.is_alphanumeric() && c != '.');
        let tok = tok.strip_suffix("'s").or_else(|| tok.strip_suffix("’s")).unwrap_or(tok);
        let tok = tok.trim_end_matches(|c: char| c == '?' || c == ',' || c == ':' || c == ';');
        let starts_upper = tok.chars().next().is_some_and(|c| c.is_uppercase());
        let is_connector = matches!(tok, "de" | "del" | "la" | "van" | "von") && !cur.is_empty();
        let is_initial = tok.len() <= 3 && tok.ends_with('.') && starts_upper;
        let clean = if is_initial { tok } else { tok.trim_end_matches('.') };

        if (starts_upper && !is_stop_cap(clean)) || is_connector {
            if !clean.is_empty() {
                cur.push(clean.to_string());
            }
        } else {
            if cur.len() >= 2 || (cur.len() == 1 && cur[0].len() >= 4) {
                let s = cur.join(" ");
                if !is_stop_cap(&s) && !entities.contains(&s) {
                    entities.push(s);
                }
            }
            cur.clear();
        }
    }
    if cur.len() >= 2 || (cur.len() == 1 && cur[0].len() >= 4) {
        let s = cur.join(" ");
        if !is_stop_cap(&s) && !entities.contains(&s) {
            entities.push(s);
        }
    }
    // Filter out single-word noise like "Give" or "Baseball" if multi-word entities exist
    if entities.iter().any(|e| e.contains(' ')) {
        entities.retain(|e| e.contains(' '));
    }
    entities
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn plans_compare_multi_season_and_pitcher_queries() {
        let p1 = plan_query("In the 2024 MLB regular season, who had more runs batted in: Anthony Volpe or Carlos Santana?");
        assert_eq!(p1.intent, QueryIntent::MultiHopCompare);
        assert_eq!(p1.seasons, vec![2024]);
        assert_eq!(p1.entities, vec!["Anthony Volpe", "Carlos Santana"]);
        assert_eq!(p1.sub_queries.len(), 2);
        assert_eq!(p1.metric_hint.as_deref(), Some("rbi"));

        let p2 = plan_query("How many regular-season home runs did Julio Franco hit in total from 1988 through 1992?");
        assert_eq!(p2.intent, QueryIntent::MultiHopCompare);
        assert_eq!(p2.seasons, vec![1988, 1989, 1990, 1991, 1992]);
        assert_eq!(p2.sub_queries.len(), 5);

        let p3 = plan_query("How many home runs allowed did Joe Nuxhall allow as a pitcher in the 1959 MLB regular season?");
        assert_eq!(p3.role_hint, Some(RoleHint::Pitcher));
        assert_eq!(p3.metric_hint.as_deref(), Some("p_hr"));

        let p4 = plan_query("How many hits did J. D. Drew have in the 2009 MLB regular season (all teams combined)?");
        assert_eq!(p4.entities, vec!["J. D. Drew"]);

        let p5 = plan_query("Who led the 2008 Atlanta Braves in runs batted in (counting only games for that club)?");
        assert_eq!(p5.intent, QueryIntent::SetAggregate);
        assert_eq!(p5.role_hint, Some(RoleHint::Team));
        assert_eq!(p5.entities, vec!["Atlanta Braves"]);
    }
}
