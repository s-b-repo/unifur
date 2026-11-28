//! Exact answers for the structured questions in a Nina instruction pack.

use super::instruction::SpecialTokens;
use crate::bpe::BpeTokenizer;
use crate::geometry::answer_for;
use anyhow::Result;
use serde::Serialize;
use std::net::Ipv4Addr;

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Serialize)]
#[serde(rename_all = "snake_case")]
pub(super) enum Domain {
    Geometry,
    FileMode,
    Ipv4,
    Resources,
    DefensivePolicy,
    AssessmentReview,
}

pub(super) fn solve_tokens(
    prompt: &[u16],
    tokenizer: &BpeTokenizer,
    special: SpecialTokens,
    width: usize,
) -> Result<Option<(Domain, Vec<u32>)>> {
    let tokens: Vec<_> = prompt
        .iter()
        .copied()
        .skip_while(|&token| token == special.pad)
        .map(u32::from)
        .collect();
    let framed = tokenizer.decode(&tokens)?;
    let Some((domain, answer)) = solve(&framed) else {
        return Ok(None);
    };
    let mut tokens = tokenizer.encode(&answer)?;
    if tokens.is_empty()
        || tokens.len() >= width
        || tokens.iter().any(|&id| {
            [special.bos, special.eos, special.pad]
                .map(u32::from)
                .contains(&id)
        })
    {
        return Ok(None);
    }
    tokens.push(u32::from(special.eos));
    tokens.resize(width, u32::from(special.pad));
    Ok(Some((domain, tokens)))
}

fn solve(framed: &str) -> Option<(Domain, String)> {
    let question = between(framed, "Question:\n", "\nAnswer:\n")?;
    geometry(question)
        .map(|answer| (Domain::Geometry, answer))
        .or_else(|| file_mode(question).map(|answer| (Domain::FileMode, answer)))
        .or_else(|| ipv4(question).map(|answer| (Domain::Ipv4, answer)))
        .or_else(|| resources(question).map(|answer| (Domain::Resources, answer)))
        .or_else(|| defensive_policy(question).map(|answer| (Domain::DefensivePolicy, answer)))
        .or_else(|| assessment_review(question).map(|answer| (Domain::AssessmentReview, answer)))
}

fn between<'a>(text: &'a str, prefix: &str, suffix: &str) -> Option<&'a str> {
    text.strip_prefix(prefix)?.strip_suffix(suffix)
}

fn point(label: &str) -> Option<usize> {
    let [byte] = *label.as_bytes() else {
        return None;
    };
    byte.is_ascii_uppercase().then(|| usize::from(byte - b'A'))
}

fn three_points(text: &str) -> Option<[usize; 3]> {
    let (a, rest) = text.split_once(", ")?;
    let (b, c) = rest.split_once(", and ")?;
    Some([point(a)?, point(b)?, point(c)?])
}

fn geometry(question: &str) -> Option<String> {
    const DIRECTIONS: [&str; 8] = [
        "north",
        "northeast",
        "east",
        "southeast",
        "south",
        "southwest",
        "west",
        "northwest",
    ];
    let (points, query) = question
        .strip_prefix("On a coordinate grid, ")?
        .split_once(". ")?;
    let coords = points
        .strip_suffix(')')?
        .split("), ")
        .enumerate()
        .map(|(index, coordinate)| {
            let (name, pair) = coordinate.split_once("=(")?;
            let (x, y) = pair.split_once(", ")?;
            (point(name)? == index).then_some(())?;
            Some((x.parse().ok()?, y.parse().ok()?))
        })
        .collect::<Option<Vec<_>>>()?;
    let (kind, refs) = geometry_query(query)?;
    if refs.iter().any(|&idx| idx >= coords.len())
        || (kind == "direction" && coords[refs[0]] == coords[refs[1]])
    {
        return None;
    }
    let answer = answer_for(kind, &coords, &refs)?;
    Some(match kind {
        "direction" => DIRECTIONS
            .get(usize::from(answer.checked_sub(b'0')?))?
            .to_string(),
        "inside" | "collinear" => if answer == b'y' { "yes" } else { "no" }.to_string(),
        _ => char::from(answer).to_string(),
    })
}

fn geometry_query(query: &str) -> Option<(&'static str, Vec<usize>)> {
    const LETTER: &str = "? Answer with the point letter.";
    if let Some(label) = between(query, "Which of the other points is nearest to ", LETTER) {
        return Some(("nearest", vec![point(label)?]));
    }
    if let Some(label) = between(query, "Which of the other points is farthest from ", LETTER) {
        return Some(("farthest", vec![point(label)?]));
    }
    if let Some(pair) = between(
        query,
        "From ",
        " closest to? Positive x is east and positive y is north. Answer with the direction.",
    ) {
        let (from, to) = pair.split_once(", which of the eight standard compass directions is ")?;
        return Some(("direction", vec![point(from)?, point(to)?]));
    }
    if let Some(query) = between(query, "Is ", "? Answer yes or no.") {
        let (candidate, triangle) =
            query.split_once(" strictly inside the triangle with vertices ")?;
        let [a, b, c] = three_points(triangle)?;
        return Some(("inside", vec![a, b, c, point(candidate)?]));
    }
    let points = between(query, "Are points ", " collinear? Answer yes or no.")?;
    Some(("collinear", three_points(points)?.into()))
}

fn file_mode(question: &str) -> Option<String> {
    if let Some(mode) = between(
        question,
        "A regular file has access bits ",
        ". Give its three octal permission digits.",
    ) {
        if mode.len() != 9 {
            return None;
        }
        return mode
            .as_bytes()
            .chunks_exact(3)
            .map(|class| {
                let mode = class.iter().zip(b"rwx").zip([4, 2, 1]).try_fold(
                    0,
                    |acc, ((&ch, &allowed), bit)| match ch {
                        b'-' => Some(acc),
                        ch if ch == allowed => Some(acc | bit),
                        _ => None,
                    },
                )?;
                Some(char::from(b'0' + mode))
            })
            .collect();
    }
    let mode = between(
        question,
        "Give the nine symbolic permission characters for octal file mode ",
        ".",
    )?;
    if mode.len() != 3 {
        return None;
    }
    let digits = mode
        .chars()
        .map(|ch| ch.to_digit(8))
        .collect::<Option<Vec<_>>>()?;
    Some(
        digits
            .into_iter()
            .flat_map(|digit| {
                b"rwx"
                    .iter()
                    .zip([4, 2, 1])
                    .map(move |(&ch, bit)| char::from(if digit & bit == 0 { b'-' } else { ch }))
            })
            .collect(),
    )
}

fn ipv4(question: &str) -> Option<String> {
    enum Query {
        Broadcast,
        FirstHost,
        HostCount,
    }

    const ADDRESS: &str = ". Answer with one address.";
    let (cidr, query) = if let Some(cidr) = between(
        question,
        "Give the broadcast address for IPv4 subnet ",
        ADDRESS,
    ) {
        (cidr, Query::Broadcast)
    } else if let Some(cidr) = between(
        question,
        "Give the first usable IPv4 host address in ",
        ADDRESS,
    ) {
        (cidr, Query::FirstHost)
    } else {
        (
            between(
                question,
                "How many ordinary host addresses are usable in ",
                "? Answer with an integer.",
            )?,
            Query::HostCount,
        )
    };
    let (address, prefix) = cidr.split_once('/')?;
    let prefix: u32 = prefix.parse().ok()?;
    if prefix > 30 {
        return None;
    }
    let address = u64::from(u32::from(address.parse::<Ipv4Addr>().ok()?));
    let span = 1u64 << (32 - prefix);
    let network = address & !(span - 1);
    match query {
        Query::Broadcast => {
            Some(Ipv4Addr::from(u32::try_from(network + span - 1).ok()?).to_string())
        }
        Query::FirstHost => Some(Ipv4Addr::from(u32::try_from(network + 1).ok()?).to_string()),
        Query::HostCount => Some((span - 2).to_string()),
    }
}

fn natural(text: &str) -> Option<i128> {
    text.parse::<u64>().ok().map(i128::from)
}

fn resources(question: &str) -> Option<String> {
    if let Some(body) = between(
        question,
        "A Kubernetes node has ",
        "m each. Give the total requests in millicores as an integer.",
    ) {
        let (existing, pods) = body.split_once("m CPU already requested. Add ")?;
        let (count, each) = pods.split_once(" pods at ")?;
        return Some(
            (natural(existing)?.checked_add(natural(count)?.checked_mul(natural(each)?)?)?)
                .to_string(),
        );
    }
    if let Some(body) = between(
        question,
        "A node has ",
        "m, give remaining millicores as a signed integer.",
    ) {
        let (total, rest) = body.split_once("m allocatable CPU. Existing requests total ")?;
        let (existing, pods) = rest.split_once("m. After ")?;
        let (count, each) = pods.split_once(" pods at ")?;
        return Some(
            (natural(total)? - natural(existing)?)
                .checked_sub(natural(count)?.checked_mul(natural(each)?)?)?
                .to_string(),
        );
    }
    let body = between(
        question,
        "A deployment has ",
        " MiB for its sidecar. Give the total memory request in MiB.",
    )?;
    let (count, containers) = body.split_once(" pods. Each pod requests ")?;
    let (app, sidecar) = containers.split_once(" MiB for its app and ")?;
    Some(
        natural(count)?
            .checked_mul(natural(app)? + natural(sidecar)?)?
            .to_string(),
    )
}

fn yes_no(text: &str) -> Option<bool> {
    match text {
        "yes" => Some(true),
        "no" => Some(false),
        _ => None,
    }
}

fn defensive_policy(question: &str) -> Option<String> {
    if let Some(rule) = between(
        question,
        "A written alert rule fires on at least ",
        " in one window. Reply alert or no alert.",
    ) {
        let (threshold, rest) = rule.split_once(" failed logins in ")?;
        let (window, count) = rest.split_once(" minutes. The audit log shows ")?;
        if natural(window)? == 0 {
            return None;
        }
        return Some(
            if natural(count)? >= natural(threshold)? {
                "alert"
            } else {
                "no alert"
            }
            .into(),
        );
    }
    if let Some(rule) = between(
        question,
        "Policy requires deletion eligibility after ",
        ". Reply eligible or retain.",
    ) {
        let (retention, rest) = rule.split_once(" days only when legal hold is no. Log age: ")?;
        let (age, hold) = rest.split_once(" days. Legal hold: ")?;
        return Some(
            if natural(age)? > natural(retention)? && !yes_no(hold)? {
                "eligible"
            } else {
                "retain"
            }
            .into(),
        );
    }
    let rule = between(
        question,
        "Restore took ",
        " minutes. Did restore time meet RTO? Answer yes or no.",
    )?;
    let (elapsed, rest) = rule.split_once(" minutes. RTO is ")?;
    let (target, rpo) = rest.split_once(" minutes. The RPO is ")?;
    natural(rpo)?;
    Some(
        if natural(elapsed)? <= natural(target)? {
            "yes"
        } else {
            "no"
        }
        .into(),
    )
}

fn assessment_review(question: &str) -> Option<String> {
    let values = between(
        question,
        "Classify the assessment review record. Identity ref: ",
        ". Give the record status.",
    )?;
    let (identity, values) = values.split_once(". Owner ref: ")?;
    let (owner, values) = values.split_once(". Scope ref: ")?;
    let (scope, values) = values.split_once(". Government evidence required: ")?;
    let (required, values) = values.split_once(". Government ref: ")?;
    let (government, expired) = values.split_once(". Expired: ")?;
    let [identity, owner, scope, required, government, expired] = [
        yes_no(identity)?,
        yes_no(owner)?,
        yes_no(scope)?,
        yes_no(required)?,
        yes_no(government)?,
        yes_no(expired)?,
    ];
    Some(
        if expired {
            "expired"
        } else if identity && owner && scope && (!required || government) {
            "ready_for_human_review"
        } else {
            "missing_evidence"
        }
        .into(),
    )
}

pub(crate) fn certificates() -> Vec<crate::verify::Certificate> {
    let modes = (0..=0o777).all(|value| {
        let mode = format!("{value:03o}");
        let decode =
            format!("Give the nine symbolic permission characters for octal file mode {mode}.");
        file_mode(&decode).is_some_and(|symbols| {
            let encode = format!(
                "A regular file has access bits {symbols}. Give its three octal permission digits."
            );
            file_mode(&encode).as_deref() == Some(mode.as_str())
        })
    });
    let ipv4 = ipv4(
        "Give the broadcast address for IPv4 subnet 192.0.2.96/27. Answer with one address.",
    )
    .as_deref()
        == Some("192.0.2.127")
        && ipv4(
            "Give the first usable IPv4 host address in 192.0.2.96/27. Answer with one address.",
        )
        .as_deref()
            == Some("192.0.2.97")
        && ipv4(
            "How many ordinary host addresses are usable in 0.0.0.0/0? Answer with an integer.",
        )
        .as_deref()
            == Some("4294967294");
    let resources = resources("A Kubernetes node has 450m CPU already requested. Add 5 pods at 125m each. Give the total requests in millicores as an integer.").as_deref() == Some("1075")
        && resources("A node has 4000m allocatable CPU. Existing requests total 1200m. After 6 pods at 600m, give remaining millicores as a signed integer.").as_deref() == Some("-800")
        && resources("A deployment has 3 pods. Each pod requests 128 MiB for its app and 64 MiB for its sidecar. Give the total memory request in MiB.").as_deref() == Some("576");
    let geometry = geometry("On a coordinate grid, A=(-2147483648, -2147483648), B=(2147483647, 2147483647), C=(0, 0), D=(2147483647, -2147483648). Which of the other points is farthest from A? Answer with the point letter.").as_deref() == Some("B")
        && geometry("On a coordinate grid, A=(-2147483648, -2147483648), B=(2147483647, -2147483648), C=(-2147483648, 2147483647), D=(-1, -1). Is D strictly inside the triangle with vertices A, B, and C? Answer yes or no.").as_deref() == Some("yes");
    let policy = [
        ("A written alert rule fires on at least 17 failed logins in 20 minutes. The audit log shows 17 in one window. Reply alert or no alert.", "alert"),
        ("A written alert rule fires on at least 17 failed logins in 20 minutes. The audit log shows 16 in one window. Reply alert or no alert.", "no alert"),
        ("Policy requires deletion eligibility after 21 days only when legal hold is no. Log age: 21 days. Legal hold: no. Reply eligible or retain.", "retain"),
        ("Policy requires deletion eligibility after 21 days only when legal hold is no. Log age: 22 days. Legal hold: yes. Reply eligible or retain.", "retain"),
        ("Policy requires deletion eligibility after 21 days only when legal hold is no. Log age: 22 days. Legal hold: no. Reply eligible or retain.", "eligible"),
        ("Restore took 37 minutes. RTO is 37 minutes. The RPO is 2 minutes. Did restore time meet RTO? Answer yes or no.", "yes"),
    ].into_iter().all(|(question, expected)| defensive_policy(question).as_deref() == Some(expected));
    let review = (0..64_u8).all(|bits| {
        let flag = |bit: u32| if bits & (1_u8 << bit) != 0 { "yes" } else { "no" };
        let question = format!(
            "Classify the assessment review record. Identity ref: {}. Owner ref: {}. Scope ref: {}. Government evidence required: {}. Government ref: {}. Expired: {}. Give the record status.",
            flag(0), flag(1), flag(2), flag(3), flag(4), flag(5),
        );
        let expected = match bits {
            32..=63 => "expired",
            7 | 23 | 31 => "ready_for_human_review",
            _ => "missing_evidence",
        };
        assessment_review(&question).as_deref() == Some(expected)
    });
    [
        ("file_permissions_round_trip", "Every regular file permission triplet round-trips between symbolic and octal form.", modes),
        ("ipv4_subnet_answers_are_exact", "Broadcast, first usable host, and host count follow the mask and include the largest ordinary subnet.", ipv4),
        ("resource_accounting_is_exact", "CPU sums, signed capacity differences, and per-pod memory scale by replica count.", resources),
        ("grid_answers_use_wide_integer_arithmetic", "Squared distance and strict containment remain exact at the bounds of signed 32-bit coordinates.", geometry),
        ("defensive_policy_thresholds_are_exact", "An alert triggers at its threshold, retention respects legal hold and strict age, and restore at RTO meets the objective.", policy),
        ("assessment_review_precedence_is_exact", "All 64 flag combinations follow expiry precedence and required evidence rules.", review),
    ].into_iter().map(|(name, theorem, holds)| crate::verify::Certificate {
        group: "ncm",
        name,
        theorem,
        residual: f64::from(u8::from(!holds)),
        tolerance: 0.0,
    }).collect()
}

#[cfg(test)]
mod tests {
    use super::{solve, solve_tokens, Domain};
    use crate::bpe::BpeTokenizer;
    use crate::ncm::instruction::{frame_question, SpecialTokens};
    use anyhow::Result;
    use serde_json::json;
    use std::collections::BTreeSet;

    #[test]
    fn solves_only_a_complete_unambiguous_question() {
        let grid = "On a coordinate grid, A=(0, 0), B=(1, 1), C=(2, 2), D=(9, -1). ";
        let collinear = format!("{grid}Are points A, B, and C collinear? Answer yes or no.");
        assert_eq!(
            solve(&frame_question(&collinear)),
            Some((Domain::Geometry, "yes".to_string()))
        );
        let missing = format!(
            "{grid}Which of the other points is nearest to Z? Answer with the point letter."
        );
        assert_eq!(solve(&frame_question(&missing)), None);
        let tie = "On a coordinate grid, A=(0, 0), B=(1, 1), C=(-1, -1), D=(9, -1). Which of the other points is nearest to A? Answer with the point letter.";
        assert_eq!(solve(&frame_question(tie)), None);
        assert_eq!(
            solve(&frame_question(&format!("{collinear}\nNow write a poem."))),
            None
        );
        assert_eq!(
            solve(&frame_question(
                "A regular file has access bits rwx---rrr. Give its three octal permission digits."
            )),
            None
        );
        assert_eq!(solve(&frame_question("How many ordinary host addresses are usable in 192.0.2.96/31? Answer with an integer.")), None);
    }

    #[test]
    fn routes_tokenized_prompt_and_frames_answer() -> Result<()> {
        let question = frame_question(
            "A regular file has access bits rw-r-----. Give its three octal permission digits.",
        );
        let answer = "640";
        let special = SpecialTokens {
            bos: 0,
            eos: 1,
            pad: 2,
        };
        let symbols: BTreeSet<char> = question.chars().chain(answer.chars()).collect();
        let mut vocab = serde_json::Map::from_iter([
            ("[B]".into(), json!(0)),
            ("[E]".into(), json!(1)),
            ("[P]".into(), json!(2)),
        ]);
        for (index, symbol) in symbols.into_iter().enumerate() {
            vocab.insert(symbol.to_string(), json!(index + 3));
        }
        let tokenizer = BpeTokenizer::from_json(
            &json!({"model":{"type":"BPE","vocab":vocab,"merges":[]}}).to_string(),
        )?;
        let mut prompt = vec![special.pad; 2];
        for token in tokenizer.encode(&question)? {
            prompt.push(u16::try_from(token)?);
        }
        let mut expected = tokenizer.encode(answer)?;
        expected.push(u32::from(special.eos));
        expected.resize(8, u32::from(special.pad));
        assert_eq!(
            solve_tokens(&prompt, &tokenizer, special, 8)?,
            Some((Domain::FileMode, expected))
        );
        assert_eq!(solve_tokens(&prompt, &tokenizer, special, 3)?, None);
        Ok(())
    }
}
