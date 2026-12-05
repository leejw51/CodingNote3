//! Native CLI: random wallet, sign a message you type, verify.
//!   cargo run --release --example cli            (prompts for a message)
//!   cargo run --release --example cli -- "msg"   (message from argv)
//!   add --show-mnemonic to print the mnemonic (hidden by default)

fn main() {
    use std::io::{self, BufRead, Write};
    use test_quantum::*;

    let mut entropy = [0u8; 32];
    getrandom::fill(&mut entropy).expect("OS randomness");
    let wallet = Wallet::from_entropy(&entropy);

    println!("== ML-DSA-87 wallet (Cronos mainnet, chain id {CRONOS_MAINNET_CHAIN_ID}) ==");
    let show = std::env::args().any(|a| a == "--show-mnemonic");
    if show {
        println!("mnemonic   : {}", wallet.mnemonic());
    } else {
        let masked: Vec<&str> = wallet.mnemonic().split(' ').map(|_| "****").collect();
        println!(
            "mnemonic   : {}  (hidden, pass --show-mnemonic)",
            masked.join(" ")
        );
    }
    println!("address    : {}", wallet.address());
    let pk = wallet.public_key();
    println!(
        "public key : {} bytes, {}...",
        pk.len(),
        hex::encode(&pk[..24])
    );

    let message = match std::env::args().skip(1).find(|a| a != "--show-mnemonic") {
        Some(m) => m,
        None => {
            print!("\nmessage to sign> ");
            io::stdout().flush().unwrap();
            let mut line = String::new();
            io::stdin().lock().read_line(&mut line).unwrap();
            line.trim_end_matches(['\r', '\n']).to_string()
        }
    };

    let sig = wallet.sign(message.as_bytes());
    println!("\nmessage    : {message:?}");
    println!("signature  : {} bytes\n{}", sig.len(), hex::encode(&sig));

    let v = verify_all(&pk, message.as_bytes(), &sig, &wallet.address());
    let mark = |b| if b { "OK" } else { "FAIL" };
    println!("\nsignature valid : {}", mark(v.signature_valid));
    println!(
        "address matches : {} ({})",
        mark(v.address_matches),
        v.derived_address
    );

    let tampered = format!("{message}!");
    println!(
        "tampered message: {} (expected FAIL)",
        mark(verify_signature(&pk, tampered.as_bytes(), &sig))
    );
}
