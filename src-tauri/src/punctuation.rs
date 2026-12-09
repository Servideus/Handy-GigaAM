use anyhow::{Context, Result};
use ort::{inputs, session::Session, value::Tensor};
use std::path::Path;
use tokenizers::Tokenizer;

const MODEL_FILE: &str = "rupunct_small_int8.onnx";
const TOKENIZER_FILE: &str = "tokenizer.json";
const CONFIG_FILE: &str = "punctuation_config.json";

pub struct Punctuator {
    session: Session,
    tokenizer: Tokenizer,
    labels: Vec<String>,
}

impl Punctuator {
    pub fn load(model_dir: &Path) -> Result<Self> {
        let labels = load_labels(&model_dir.join(CONFIG_FILE))?;
        let tokenizer_path = model_dir.join(TOKENIZER_FILE);
        let tokenizer = Tokenizer::from_file(&tokenizer_path)
            .map_err(|e| anyhow::anyhow!("failed to load {}: {e}", tokenizer_path.display()))?;
        let session = Session::builder()?
            .with_intra_threads(1)
            .map_err(|e| anyhow::anyhow!(e.to_string()))?
            .commit_from_file(model_dir.join(MODEL_FILE))?;
        Ok(Self {
            session,
            tokenizer,
            labels,
        })
    }

    pub fn restore(&mut self, text: &str) -> Result<String> {
        let words: Vec<&str> = text.split_whitespace().collect();
        if words.is_empty() {
            return Ok(text.to_string());
        }

        let encoding = self
            .tokenizer
            .encode(text, true)
            .map_err(|e| anyhow::anyhow!("punctuation tokenization failed: {e}"))?;
        let seq = encoding.get_ids().len();
        let ids: Vec<i64> = encoding.get_ids().iter().map(|&v| v as i64).collect();
        let mask: Vec<i64> = encoding
            .get_attention_mask()
            .iter()
            .map(|&v| v as i64)
            .collect();

        let outputs = self.session.run(inputs![
            "input_ids" => Tensor::from_array(([1usize, seq], ids.into_boxed_slice()))?,
            "attention_mask" => Tensor::from_array(([1usize, seq], mask.into_boxed_slice()))?,
            "token_type_ids" => Tensor::from_array(([1usize, seq], vec![0i64; seq].into_boxed_slice()))?
        ])?;
        let (_, logits) = outputs["logits"].try_extract_tensor::<f32>()?;
        let label_count = self.labels.len();
        if logits.len() != seq * label_count {
            anyhow::bail!("unexpected punctuation output size: {}", logits.len());
        }

        let token_labels: Vec<usize> = logits.chunks_exact(label_count).map(argmax).collect();
        let mut word_labels = vec![31usize; words.len()]; // LOWER_O
        let mut seen = vec![false; words.len()];
        for (token_index, word_id) in encoding.get_word_ids().iter().enumerate() {
            if let Some(word_index) = word_id.map(|id| id as usize) {
                if word_index < words.len() && !seen[word_index] {
                    seen[word_index] = true;
                    word_labels[word_index] = token_labels[token_index];
                }
            }
        }

        Ok(words
            .iter()
            .zip(word_labels)
            .map(|(word, label)| {
                process_token(
                    word,
                    self.labels
                        .get(label)
                        .map(String::as_str)
                        .unwrap_or("LOWER_O"),
                )
            })
            .collect::<Vec<_>>()
            .join(" "))
    }
}

fn load_labels(path: &Path) -> Result<Vec<String>> {
    let config: serde_json::Value = serde_json::from_str(
        &std::fs::read_to_string(path)
            .with_context(|| format!("failed to read {}", path.display()))?,
    )?;
    let map = config["id2label"]
        .as_object()
        .context("punctuation config has no id2label")?;
    let mut labels = vec![String::new(); map.len()];
    for (id, label) in map {
        let index = id.parse::<usize>()?;
        if index >= labels.len() {
            anyhow::bail!("punctuation label index {index} is out of range");
        }
        labels[index] = label.as_str().context("invalid punctuation label")?.into();
    }
    if labels.iter().any(String::is_empty) {
        anyhow::bail!("punctuation labels are not contiguous");
    }
    Ok(labels)
}

fn argmax(values: &[f32]) -> usize {
    values
        .iter()
        .enumerate()
        .max_by(|a, b| a.1.total_cmp(b.1))
        .map(|(index, _)| index)
        .unwrap_or(31)
}

fn process_token(token: &str, label: &str) -> String {
    let (mut token, punctuation) = if let Some(value) = label.strip_prefix("UPPER_TOTAL_") {
        (token.to_uppercase(), value)
    } else if let Some(value) = label.strip_prefix("UPPER_") {
        let mut chars = token.chars();
        let first: String = chars
            .next()
            .map(|c| c.to_uppercase().collect())
            .unwrap_or_default();
        (format!("{}{}", first, chars.as_str().to_lowercase()), value)
    } else if let Some(value) = label.strip_prefix("LOWER_") {
        (token.to_string(), value)
    } else {
        return token.to_string();
    };

    token.push_str(match punctuation {
        "PERIOD" => ".",
        "COMMA" => ",",
        "QUESTION" => "?",
        "TIRE" => "—",
        "VOSKL" => "!",
        "DVOETOCHIE" => ":",
        "PERIODCOMMA" => ";",
        "DEFIS" => "-",
        "QUESTIONVOSKL" => "?!",
        "MNOGOTOCHIE" => "...",
        _ => "",
    });
    token
}

/// True when the text is written in Russian letters: the punctuation model knows only Russian.
/// Latin text (English, Uzbek) and Cyrillic with other letters (Kazakh, Kyrgyz) stay as they are.
pub fn is_russian(text: &str) -> bool {
    let (mut russian, mut latin) = (0usize, 0usize);
    for c in text.chars().flat_map(char::to_lowercase) {
        match c {
            'а'..='я' | 'ё' => russian += 1,
            'a'..='z' => latin += 1,
            c if ('\u{0400}'..='\u{04FF}').contains(&c) => return false,
            _ => {}
        }
    }
    russian > latin
}

#[cfg(test)]
mod tests {
    use super::{is_russian, process_token, Punctuator};
    use transcribe_rs::{
        onnx::{gigaam::GigaAMModel, Quantization},
        SpeechModel, TranscribeOptions,
    };

    #[test]
    fn restores_case_and_punctuation() {
        assert_eq!(process_token("привет", "UPPER_COMMA"), "Привет,");
        assert_eq!(process_token("мир", "LOWER_QUESTION"), "мир?");
    }

    #[test]
    fn punctuates_only_russian() {
        assert!(is_russian("привет как дела"));
        assert!(is_russian("Открой файл README"));
        assert!(!is_russian("hello how are you"));
        assert!(!is_russian("сәлеметсіз бе"));
        assert!(!is_russian(""));
    }

    #[test]
    #[ignore = "requires the downloaded RUPunct model"]
    fn restores_reference_text_with_model() {
        let dir = std::env::var("HANDY_PUNCT_MODEL_DIR").unwrap();
        let mut punctuator = Punctuator::load(std::path::Path::new(&dir)).unwrap();
        assert_eq!(
            punctuator
                .restore("шестьдесят тысяч тенге сколько будет стоить")
                .unwrap(),
            "Шестьдесят тысяч тенге, сколько будет стоить?"
        );
    }

    #[test]
    #[ignore = "requires the downloaded GigaAM model and a recording"]
    fn transcribes_recording_with_punctuation() {
        let dir = std::env::var("HANDY_GIGAAM_MODEL_DIR").unwrap();
        let audio = std::env::var("HANDY_GIGAAM_TEST_AUDIO").unwrap();
        let path = std::path::Path::new(&dir);
        let mut model = GigaAMModel::load(path, &Quantization::FP16).unwrap();
        let raw = model
            .transcribe_file(std::path::Path::new(&audio), &TranscribeOptions::default())
            .unwrap()
            .text;
        let restored = Punctuator::load(path).unwrap().restore(&raw).unwrap();

        assert!(!raw.is_empty());
        assert_ne!(restored, raw);
        println!("raw: {raw}\npunctuated: {restored}");
    }
}
