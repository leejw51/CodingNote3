//! Hybrid envelope demo (secp256k1 ECDH + ML-KEM-1024): Alice seals a secret
//! to Bob's public encryption key, Bob opens it.
//!   cargo run --release --example envelope             (seals a random 32-byte room key)
//!   cargo run --release --example envelope -- "text"   (seals your text)

use test_quantum::{envelope, fill_random, Wallet};

fn random_wallet() -> Wallet {
    let mut entropy = [0u8; 32];
    fill_random(&mut entropy).expect("OS randomness");
    Wallet::from_entropy(&entropy)
}

fn main() {
    let (bob, eve) = (random_wallet(), random_wallet());
    let bob_public = bob.encryption_public_key();
    let context = "room-42:1"; // the messenger binds an envelope to "room:epoch"

    let secret = match std::env::args().nth(1) {
        Some(text) => text.into_bytes(),
        None => {
            let mut room_key = [0u8; 32];
            fill_random(&mut room_key).expect("OS randomness");
            room_key.to_vec()
        }
    };
    let show = |b: &[u8]| match std::str::from_utf8(b) {
        Ok(t) if std::env::args().len() > 1 => format!("{t:?}"),
        _ => hex::encode(b),
    };
    let mark = |ok: bool| if ok { "OK" } else { "FAIL" };

    println!("== Hybrid envelope: secp256k1 ECDH + ML-KEM-1024 ==");
    println!("Bob address        : {}", bob.address());
    println!(
        "Bob encryption key : {} bytes (33 secp256k1 + 1568 ML-KEM), {}...",
        bob_public.len(),
        hex::encode(&bob_public[..24])
    );
    println!("context            : {context}");
    println!("secret ({} bytes)   : {}", secret.len(), show(&secret));

    let sealed = envelope::seal(&bob_public, context, &secret).expect("seal");
    println!(
        "\nenvelope           : {} bytes ({} overhead)\n{}",
        sealed.len(),
        envelope::OVERHEAD,
        hex::encode(&sealed)
    );

    let opened = bob.open_envelope(context, &sealed);
    println!(
        "\nBob opens          : {}",
        mark(opened.as_deref() == Ok(&secret[..]))
    );
    if let Ok(plain) = &opened {
        println!("recovered secret   : {}", show(plain));
    }

    println!("-- these must all FAIL --");
    println!(
        "Eve opens          : {}",
        mark(eve.open_envelope(context, &sealed).is_ok())
    );
    println!(
        "wrong context      : {}",
        mark(bob.open_envelope("room-42:2", &sealed).is_ok())
    );
    let mut tampered = sealed.clone();
    tampered[100] ^= 1; // inside the ML-KEM ciphertext
    println!(
        "tampered envelope  : {}",
        mark(bob.open_envelope(context, &tampered).is_ok())
    );
}
