//! wasm-bindgen layer for the browser.

use crate::Wallet;
use wasm_bindgen::prelude::*;

#[wasm_bindgen]
extern "C" {
    // Web Crypto CSPRNG; available in browsers, workers and Node >= 19.
    #[wasm_bindgen(js_namespace = crypto, js_name = getRandomValues, catch)]
    fn get_random_values(buf: &mut [u8]) -> Result<(), JsValue>;
}

pub(crate) fn fill_random(buf: &mut [u8]) -> Result<(), String> {
    get_random_values(buf).map_err(|_| "crypto.getRandomValues failed".to_string())
}

#[wasm_bindgen]
pub struct PqWallet {
    inner: Wallet,
}

#[wasm_bindgen]
impl PqWallet {
    /// Create a brand-new random wallet (24-word mnemonic).
    pub fn random() -> Result<PqWallet, JsValue> {
        let mut entropy = [0u8; 32];
        get_random_values(&mut entropy)?;
        if entropy == [0u8; 32] {
            return Err(JsValue::from_str(
                "crypto.getRandomValues returned no entropy",
            ));
        }
        Ok(PqWallet {
            inner: Wallet::from_entropy(&entropy),
        })
    }

    /// Restore from a BIP-39 mnemonic.
    #[wasm_bindgen(js_name = fromMnemonic)]
    pub fn from_mnemonic(phrase: &str) -> Result<PqWallet, JsValue> {
        Wallet::from_mnemonic(phrase)
            .map(|inner| PqWallet { inner })
            .map_err(|e| JsValue::from_str(&e))
    }

    #[wasm_bindgen(getter)]
    pub fn mnemonic(&self) -> String {
        self.inner.mnemonic()
    }

    #[wasm_bindgen(getter)]
    pub fn address(&self) -> String {
        self.inner.address()
    }

    /// Hex-encoded ML-DSA-87 public key (2592 bytes).
    #[wasm_bindgen(getter, js_name = publicKey)]
    pub fn public_key(&self) -> String {
        hex::encode(self.inner.public_key())
    }

    /// Hex public encryption bundle (secp256k1 || ML-KEM-1024, 1601 bytes).
    #[wasm_bindgen(getter, js_name = encryptionKey)]
    pub fn encryption_key(&self) -> String {
        hex::encode(self.inner.encryption_public_key())
    }

    /// Open a hex hybrid envelope sealed to this wallet; returns the UTF-8 plaintext.
    #[wasm_bindgen(js_name = openEnvelope)]
    pub fn open_envelope(&self, context: &str, envelope_hex: &str) -> Result<String, JsValue> {
        let envelope =
            unhex(envelope_hex).ok_or_else(|| JsValue::from_str("envelope is not hex"))?;
        let plain = self
            .inner
            .open_envelope(context, &envelope)
            .map_err(|e| JsValue::from_str(&e))?;
        String::from_utf8(plain).map_err(|_| JsValue::from_str("plaintext is not UTF-8 text"))
    }

    /// Sign a UTF-8 message; returns the hex signature (4627 bytes).
    pub fn sign(&self, message: &str) -> String {
        hex::encode(self.inner.sign(message.as_bytes()))
    }
}

fn unhex(s: &str) -> Option<Vec<u8>> {
    let s = s.trim();
    hex::decode(s.strip_prefix("0x").unwrap_or(s)).ok()
}

/// Returns `[signatureValid, addressMatches, derivedAddress]`.
#[wasm_bindgen]
pub fn verify(
    public_key_hex: &str,
    message: &str,
    signature_hex: &str,
    address: &str,
) -> js_sys::Array {
    let out = js_sys::Array::new();
    let (pk, sig) = (unhex(public_key_hex), unhex(signature_hex));
    let v = match (pk, sig) {
        (Some(pk), Some(sig)) => crate::verify_all(&pk, message.as_bytes(), &sig, address),
        (Some(pk), None) => crate::verify_all(&pk, message.as_bytes(), &[], address),
        _ => crate::verify_all(&[], message.as_bytes(), &[], address),
    };
    out.push(&JsValue::from_bool(v.signature_valid));
    out.push(&JsValue::from_bool(v.address_matches));
    out.push(&JsValue::from_str(&v.derived_address));
    out
}

/// Seal UTF-8 `plaintext` to a hex public encryption bundle; returns the hex envelope.
#[wasm_bindgen(js_name = sealEnvelope)]
pub fn seal_envelope(
    recipient_key_hex: &str,
    context: &str,
    plaintext: &str,
) -> Result<String, JsValue> {
    let recipient =
        unhex(recipient_key_hex).ok_or_else(|| JsValue::from_str("recipient key is not hex"))?;
    crate::envelope::seal(&recipient, context, plaintext.as_bytes())
        .map(hex::encode)
        .map_err(|e| JsValue::from_str(&e))
}

#[wasm_bindgen(js_name = chainId)]
pub fn chain_id() -> u32 {
    crate::CRONOS_MAINNET_CHAIN_ID as u32
}
