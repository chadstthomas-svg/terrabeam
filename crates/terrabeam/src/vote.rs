//! Blind ballots for a swarm. Independent answers to the same items are compared by code, not by a model.
//! Agreement decides what needs a second look. It is not proof: workers on one model can share a mistake.
use crate::swarm::{hash, publish, valid, Worker};
use anyhow::{ensure, Context, Result};
use serde_json::{json, Value};
use std::{
    collections::HashSet,
    fs,
    path::{Path, PathBuf},
};

pub const VOTE: &str = "swarm_vote";
pub const TALLY: &str = "swarm_tally";
pub(crate) const MAX_ITEMS: usize = 64;
const MAX_BALLOT: usize = 16384;

#[derive(Clone)]
pub struct Voting {
    me: Worker,
    voters: Vec<String>,
}

fn read(path: &Path) -> Result<Option<Value>> {
    match fs::read(path) {
        Ok(b) => Ok(Some(serde_json::from_slice(&b)?)),
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => Ok(None),
        Err(e) => Err(e.into()),
    }
}

/// A required short text. Refused rather than redacted: two different redacted answers would look equal.
pub(crate) fn field(v: &Value, name: &str, max: usize) -> Result<String> {
    let s = v[name].as_str().map(str::trim).unwrap_or("");
    ensure!(
        !s.is_empty() && s.len() <= max,
        "each vote needs {name:?} of 1-{max} bytes"
    );
    ensure!(crate::memory::redact(s) == s, "{name} looks like a secret");
    Ok(s.to_owned())
}

/// Count one result per item. `ballots` is in voter order and None marks a voter with no ballot. Missing voters and
/// skipped items count against agreement. A tie goes to the answer of the earliest listed voter and is never "agreed".
pub(crate) fn count(voters: &[String], ballots: &[Option<Value>]) -> Vec<Value> {
    let empty = vec![];
    let mut items: Vec<(&str, Vec<(&str, Vec<&str>, &Value)>)> = vec![];
    for (who, ballot) in voters.iter().zip(ballots) {
        for v in ballot.as_ref().and_then(|b| b["votes"].as_array()).unwrap_or(&empty) {
            let (item, answer) = (v["item"].as_str().unwrap_or(""), v["answer"].as_str().unwrap_or(""));
            let i = items.iter().position(|x| x.0 == item).unwrap_or_else(|| {
                items.push((item, vec![]));
                items.len() - 1
            });
            match items[i].1.iter_mut().find(|o| o.0 == answer) {
                Some(o) => o.1.push(who),
                None => items[i].1.push((answer, vec![who], &v["evidence"])),
            }
        }
    }
    items
        .into_iter()
        .map(|(item, mut options)| {
            // stable sort, so equal counts keep voter order
            options.sort_by_key(|o| std::cmp::Reverse(o.1.len()));
            let top = options[0].1.len();
            let status = if top == voters.len() {
                "agreed"
            } else if top * 2 > voters.len() {
                "check"
            } else {
                "split"
            };
            let mut r = json!({"item":item,"status":status,"answer":options[0].0,"votes":top,"of":voters.len()});
            if status == "agreed" {
                r["evidence"] = options[0].2.clone();
            } else {
                r["options"] = options
                    .iter()
                    .map(|(a, w, e)| json!({"answer":a,"voters":w,"evidence":e}))
                    .collect();
            }
            r
        })
        .collect()
}

impl Voting {
    pub fn new(worker: Option<&Worker>, voters: &[String]) -> Result<Option<Self>> {
        if voters.is_empty() {
            return Ok(None);
        }
        ensure!(
            (2..=16).contains(&voters.len())
                && voters.iter().all(|v| valid(v))
                && voters.iter().collect::<HashSet<_>>().len() == voters.len(),
            "--voters needs 2-16 different agent IDs"
        );
        Ok(Some(Self {
            me: worker.context("--voters needs --swarm-id and --agent-id")?.clone(),
            voters: voters.to_vec(),
        }))
    }
    fn is_voter(&self) -> bool {
        self.voters.contains(&self.me.agent)
    }
    pub fn offers(&self, name: &str) -> bool {
        name == TALLY || (name == VOTE && self.is_voter())
    }
    pub fn instructions(&self) -> &'static str {
        if self.is_voter() {
            " You are a voter: answer from the sources yourself and call swarm_vote before reading any peer's notes."
        } else {
            " Before acting on work the voters were asked to do, call swarm_tally. Check every item that is not agreed against its source."
        }
    }
    pub fn tools(&self) -> Vec<Value> {
        let id = json!({"type":"string","maxLength":96});
        let mut t = vec![];
        if self.is_voter() {
            t.push(json!({"name":VOTE,"description":"Cast your one final ballot. Answer every item from the sources yourself, using the item names you were given and an exact ID or value as the answer. Peers cannot see it until the ballot closes. Send an empty votes list if you could not finish.","inputSchema":{"type":"object","additionalProperties":false,"required":["ballot","votes"],"properties":{"ballot":id,"votes":{"type":"array","maxItems":MAX_ITEMS,"items":{"type":"object","additionalProperties":false,"required":["item","answer"],"properties":{"item":id,"answer":{"type":"string","maxLength":512},"evidence":{"type":"string","maxLength":1024}}}}}}}));
        }
        let mut properties = json!({"ballot":id});
        if !self.is_voter() {
            properties["close"] = json!({"type":"boolean","description":"Close now without the missing voters. They count against agreement."});
        }
        t.push(json!({"name":TALLY,"description":"Count a ballot once every voter has voted. agreed = all voters gave the same answer. check = a majority did, so verify it against the source. split = no majority, so work it out again. Agreement is not approval to act.","inputSchema":{"type":"object","additionalProperties":false,"required":["ballot"],"properties":properties}}));
        t
    }
    fn dir(&self, home: &Path, args: &Value, optional: &str) -> Result<(String, PathBuf)> {
        let input = args.as_object().context("expected arguments")?;
        ensure!(
            input.keys().all(|k| k == "ballot" || k == optional),
            "unexpected argument"
        );
        let ballot = args["ballot"]
            .as_str()
            .filter(|s| valid(s))
            .context("invalid ballot")?;
        let dir = home
            .join("swarm")
            .join(hash(&[&self.me.swarm]))
            .join(format!("ballot-{}", hash(&[ballot])));
        Ok((ballot.to_owned(), dir))
    }
    fn file(dir: &Path, agent: &str) -> PathBuf {
        dir.join(format!("vote-{}", hash(&[agent])))
    }
    pub fn vote(&self, home: &Path, args: &Value) -> Result<Value> {
        let (ballot, dir) = self.dir(home, args, "votes")?;
        let raw = args["votes"].as_array().context("expected votes")?;
        ensure!(raw.len() <= MAX_ITEMS, "at most {MAX_ITEMS} votes");
        let (mut votes, mut seen) = (vec![], HashSet::new());
        for v in raw {
            ensure!(
                v.as_object().is_some_and(|o| o.keys().all(|k| ["item", "answer", "evidence"].contains(&k.as_str()))),
                "unexpected field in a vote"
            );
            let (item, answer) = (field(v, "item", 96)?, field(v, "answer", 512)?);
            ensure!(seen.insert(item.clone()), "one vote per item");
            let evidence = match &v["evidence"] {
                Value::Null => "",
                e => e.as_str().filter(|s| s.len() <= 1024).context("evidence must be text of at most 1024 bytes")?,
            };
            votes.push(json!({"item":item,"answer":answer,"evidence":crate::memory::redact(evidence)}));
        }
        let note = json!({"ballot":ballot,"agent":self.me.agent,"voters":self.voters,"votes":votes});
        ensure!(note.to_string().len() <= MAX_BALLOT, "ballot over {MAX_BALLOT} bytes");
        let path = Self::file(&dir, &self.me.agent);
        let receipt = json!({"ballot":ballot,"recorded":true,"items":votes.len()});
        if let Some(old) = read(&path)? {
            ensure!(old == note, "you already voted and a ballot is final");
            return Ok(receipt);
        }
        ensure!(!dir.join("closed").exists(), "ballot closed");
        if !publish(&dir, &path, &note)? {
            ensure!(read(&path)?.as_ref() == Some(&note), "you already voted and a ballot is final");
        }
        Ok(receipt)
    }
    fn ballots(&self, dir: &Path, ballot: &str) -> Result<Vec<Option<Value>>> {
        self.voters
            .iter()
            .map(|a| {
                let b = read(&Self::file(dir, a))?;
                if let Some(b) = &b {
                    ensure!(b["agent"] == *a && b["ballot"] == ballot, "ballot mismatch");
                    ensure!(b["voters"] == json!(self.voters), "workers were started with different --voters");
                }
                Ok(b)
            })
            .collect()
    }
    pub fn tally(&self, home: &Path, args: &Value) -> Result<Value> {
        let (ballot, dir) = self.dir(home, args, "close")?;
        let close = match &args["close"] {
            Value::Null => false,
            v => v.as_bool().context("close must be true or false")?,
        };
        ensure!(!close || !self.is_voter(), "a voter cannot close the ballot");
        let result = dir.join("result");
        if !result.exists() {
            let missing = |b: &[Option<Value>]| -> Vec<String> {
                self.voters.iter().zip(b).filter(|(_, b)| b.is_none()).map(|(a, _)| a.clone()).collect()
            };
            let waiting = missing(&self.ballots(&dir, &ballot)?);
            // a leftover marker means an earlier close was interrupted: finish it
            if !waiting.is_empty() && !close && !dir.join("closed").exists() {
                return Ok(json!({"ballot":ballot,"closed":false,"waiting_for":waiting}));
            }
            ensure!(waiting.len() < self.voters.len(), "no votes to count");
            // refuse new ballots first, then count. The first stored result is the result for everyone.
            publish(&dir, &dir.join("closed"), &json!({"by":self.me.agent}))?;
            let ballots = self.ballots(&dir, &ballot)?;
            publish(
                &dir,
                &result,
                &json!({"ballot":ballot,"closed":true,"voters":self.voters,"missing":missing(&ballots),"items":count(&self.voters, &ballots)}),
            )?;
        }
        let r = read(&result)?.context("result unavailable")?;
        ensure!(r["ballot"] == ballot && r["voters"] == json!(self.voters), "workers were started with different --voters");
        Ok(r)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn ballots(b: &[&[(&str, &str)]]) -> (Vec<String>, Vec<Option<Value>>) {
        let votes = |v: &&[(&str, &str)]| {
            (!v.is_empty()).then(|| json!({"votes":v.iter().map(|(i, a)| json!({"item":i,"answer":a,"evidence":""})).collect::<Vec<_>>()}))
        };
        ((0..b.len()).map(|i| format!("w{i}")).collect(), b.iter().map(votes).collect())
    }
    fn outcome(b: &[&[(&str, &str)]]) -> Vec<(String, String, u64)> {
        let (v, b) = ballots(b);
        count(&v, &b)
            .iter()
            .map(|r| (r["status"].as_str().unwrap().into(), r["answer"].as_str().unwrap().into(), r["votes"].as_u64().unwrap()))
            .collect()
    }

    #[test]
    fn agreement_needs_every_voter() {
        let one = |s: &str, a: &str, n| vec![(s.to_owned(), a.to_owned(), n)];
        assert_eq!(outcome(&[&[("1", "a")], &[("1", "a")], &[("1", "a")]]), one("agreed", "a", 3));
        assert_eq!(outcome(&[&[("1", "b")], &[("1", "a")], &[("1", "a")]]), one("check", "a", 2));
        // a missing ballot and a skipped item are not agreement
        assert_eq!(outcome(&[&[], &[("1", "a")], &[("1", "a")]]), one("check", "a", 2));
        assert_eq!(outcome(&[&[("2", "x")], &[("1", "a")], &[("1", "a")]])[1].0, "check");
        // half is not a majority, and a tie keeps the earliest voter's answer
        assert_eq!(outcome(&[&[("1", "b")], &[("1", "a")], &[("1", "a")], &[("1", "b")]]), one("split", "b", 2));
        assert_eq!(outcome(&[&[("1", "c")], &[("1", "a")], &[("1", "b")]]), one("split", "c", 1));
        // case is kept: a near match is a disagreement, never a silent agreement
        assert_eq!(outcome(&[&[("1", "A1")], &[("1", "a1")]])[0].0, "split");
    }

    #[test]
    fn roster_is_checked() {
        let w = Worker::new(Some("run"), Some("a")).unwrap();
        let v = |x: &[&str]| Voting::new(w.as_ref(), &x.iter().map(|s| s.to_string()).collect::<Vec<_>>());
        assert!(v(&[]).unwrap().is_none());
        assert!(v(&["a"]).is_err() && v(&["a", "a"]).is_err() && v(&["a", "../b"]).is_err());
        assert!(v(&["a", "b"]).unwrap().unwrap().offers(VOTE));
        assert!(!v(&["b", "c"]).unwrap().unwrap().offers(VOTE));
    }
}
