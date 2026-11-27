use super::*;
use anyhow::Context;

use openssl::{
    ssl::{
        Ssl, SslContext, SslMethod, SslOptions, SslSessionCacheMode, SslStream, SslVerifyMode,
        SslVersion,
    },
    x509::{X509, store::X509StoreBuilder},
};
use std::io::{BufRead as VisitBufRead, Read as VisitRead, Write as VisitWrite};
use std::net::{SocketAddr as VisitAddress, TcpStream as VisitTcp};
use std::path::Path as VisitPath;
pub(super) const VISIT_HOST: &str = "gem-owner.lotte.test";
pub(super) const VISIT_METHODS: [(u8, &str); 4] = [
    (0, "raw"),
    (1, "vida_per_token"),
    (2, "vida_batched"),
    (5, "block_fast"),
];
pub(super) const VISIT_STAGES: [&str; 4] = ["coarse", "fine", "rerank", "all"];
pub(super) fn owner_key_for_server() -> [u8; 32] {
    SigningKey::from_bytes(&[19; 32]).verifying_key().to_bytes()
}
pub(super) fn visit_method(p: u8) -> anyhow::Result<&'static str> {
    VISIT_METHODS
        .iter()
        .chain(UNIFIED_METHODS.iter())
        .find(|v| v.0 == p)
        .map(|v| v.1)
        .ok_or_else(|| anyhow::anyhow!("unknown first-visit method"))
}
#[derive(Serialize, Deserialize)]
pub(super) struct VisitBundle {
    pub(super) source: TrustedSchemeSnapshotV3,
    pub(super) stages: Vec<EAuth>,
}
pub(super) struct VisitTrust {
    pub(super) index: Hash,
    pub(super) stages: [Hash; 3],
    pub(super) postings: Option<Hash>,
    pub(super) release: Option<UnifiedRelease>,
    pub(super) book_sizes: [usize; 2],
}
pub(super) fn verify_visit(
    body: &[u8],
    keys: &[[u8; 32]; 2],
    policy: u8,
    scope: usize,
) -> anyhow::Result<VisitTrust> {
    anyhow::ensure!(scope <= 3 && body.len() <= 32768);
    if unified(policy) {
        let release: UnifiedRelease = e_decode(body)?;
        release.check(keys, policy)?;
        return release.trust(scope);
    }
    let (packet, postings): (VisitBundle, _) = decode_with_pin(body)?;
    anyhow::ensure!(
        postings.is_none() || (policy == BLOCK_POWER_METHOD && scope == 3),
        "unexpected cluster pin"
    );
    anyhow::ensure!(packet.source.owner_public_key == keys[0], "index owner key");
    validate_trusted_scheme_snapshot_v3(&packet.source)?;
    let index = packet.source.expected_manifest_digest;
    let base = packet.source.signed.manifest.source();
    let ids = if scope == 3 {
        vec![0, 1, 2]
    } else {
        vec![scope]
    };
    anyhow::ensure!(packet.stages.len() == ids.len(), "wrong manifest count");
    let (_, heights) = pop_route(policy, false);
    let mut stages = [[0; 32]; 3];
    for (a, i) in packet.stages.iter().zip(ids) {
        e_auth(a, keys[1])?;
        let m = &a.manifest;
        anyhow::ensure!(
            m.stage as usize == i
                && m.source == index
                && m.h == heights[i]
                && m.dimension == usize::from(base.dimension)
                && m.representation == e_repr(policy)
                && m.leaf_count == if i == 2 { base.document_count } else { 1 },
            "stage manifest binding"
        );
        stages[i] = hash(b"four-method.snapshot.v1", m)?;
    }
    Ok(VisitTrust {
        index,
        stages,
        postings,
        release: None,
        book_sizes: [base.coarse_count as usize, base.fine_count as usize],
    })
}
pub(super) fn visit_keys(data: &[u8]) -> anyhow::Result<[[u8; 32]; 2]> {
    anyhow::ensure!(data.len() == 64, "two long-term owner public keys");
    Ok([data[..32].try_into()?, data[32..].try_into()?])
}
/// Old releases identify their dataset outside public, even with inputs offline.
pub fn dataset_public_parent(out: &VisitPath) -> anyhow::Result<Option<&VisitPath>> {
    if let Some(parent) = out
        .parent()
        .filter(|_| out.file_name().is_some_and(|n| n == "public"))
    {
        for name in [
            ".published-dataset",
            "inputs",
            "input-bindings.json",
            "release-files.json",
            "native-material",
        ] {
            match std::fs::symlink_metadata(parent.join(name)) {
                Ok(_) => return Ok(Some(parent)),
                Err(e) if e.kind() == std::io::ErrorKind::NotFound => (),
                Err(e) => return Err(e.into()),
            }
        }
    }
    Ok(None)
}

pub fn publish_visit_bundles(input: &VisitPath, out: &VisitPath) -> anyhow::Result<()> {
    install_publication(out, &publication_packets(input, None)?, None, false)
}

pub fn publish_dataset_bundles(
    data: &VisitPath,
    trusted: &TrustedSchemeSnapshotV3,
    restored_extras: Option<&VisitPath>,
    selected: Option<&VisitPath>,
) -> anyhow::Result<()> {
    let bundles = data.join("bundles");
    let packets = publication_packets(&bundles, Some(trusted))?;
    if let Some(input) = selected {
        if input.canonicalize()? != bundles.canonicalize()? {
            anyhow::ensure!(
                publication_packets(input, None)? == packets,
                "supplied bundles differ from the active dataset"
            );
        }
    }
    install_publication(&data.join("public"), &packets, restored_extras, true)
}

fn publication_packets(
    input: &VisitPath,
    expected: Option<&TrustedSchemeSnapshotV3>,
) -> anyhow::Result<BTreeMap<String, Vec<u8>>> {
    let mut packets = BTreeMap::new();
    let keybytes = std::fs::read(input.join("anchors.bin"))?;
    let keys = visit_keys(&keybytes)?;
    packets.insert(String::from("anchors.bin"), keybytes);
    let mut population_source = false;
    let mut snapshot = None;
    for (policy, name) in VISIT_METHODS {
        let (source, auth): (TrustedSchemeSnapshotV3, [EAuth; 3]) =
            e_decode(&std::fs::read(input.join(format!("{name}.bin")))?)?;
        anyhow::ensure!(
            expected.is_none_or(|trusted| trusted == &source),
            "cached publication belongs to a different dataset snapshot"
        );
        anyhow::ensure!(
            *snapshot.get_or_insert(source.expected_manifest_digest)
                == source.expected_manifest_digest,
            "mixed source snapshots in publication"
        );
        if is_population_source(&source.signed.manifest) {
            validate_trusted_scheme_snapshot_v3(&source)?;
            anyhow::ensure!(source.owner_public_key == keys[0]);
            population_source = true;
            continue;
        }
        let oracle = std::fs::read(input.join(format!("{name}.pins")))?;
        anyhow::ensure!(oracle.len() == 128);
        for (stage, scope) in VISIT_STAGES.iter().enumerate() {
            let stages = if stage == 3 {
                auth.to_vec()
            } else {
                vec![auth[stage].clone()]
            };
            let pin = if policy == BLOCK_POWER_METHOD && stage == 3 {
                cluster_postings::publication_root(input, &source, keys[1])?
            } else {
                None
            };
            let bytes = encode_with_pin(
                &VisitBundle {
                    source: source.clone(),
                    stages,
                },
                pin,
            )?;
            let t = verify_visit(&bytes, &keys, policy, stage)?;
            anyhow::ensure!(oracle[..32] == t.index);
            for i in 0..3 {
                if stage == 3 || stage == i {
                    anyhow::ensure!(oracle[32 + 32 * i..64 + 32 * i] == t.stages[i]);
                }
            }
            packets.insert(format!("{name}.{scope}.bin"), bytes);
        }
    }
    if expected.is_some()
        || population_source
        || UNIFIED_METHODS.iter().any(|(_, name)| {
            input.join(format!("{name}.bin")).exists()
                || input.join(format!("{name}.pins")).exists()
        })
        || has_unified_material(input)?
    {
        for (policy, name) in UNIFIED_METHODS {
            let bytes = std::fs::read(input.join(format!("{name}.bin")))?;
            let release: UnifiedRelease = e_decode(&bytes)?;
            release.check(&keys, policy)?;
            anyhow::ensure!(
                Some(release.source.expected_manifest_digest) == snapshot,
                "mixed source snapshots in publication"
            );
            if population_source {
                release.check_population_material(input, &keys)?;
            }
            release.check_catalog(input, keys[1])?;
            if let Some(root) = release.joined_root() {
                check_joined_material(input, root, book_rows(&release.source))?;
            }
            anyhow::ensure!(
                release.audit_pins() == std::fs::read(input.join(format!("{name}.pins")))?,
                "unified publication identity"
            );
            for scope in VISIT_STAGES {
                packets.insert(format!("{name}.{scope}.bin"), bytes.clone());
            }
        }
    }
    if let Some(trusted) = expected.filter(|_| population_source) {
        check_population_shards(
            input.parent().context("missing dataset directory")?,
            trusted,
            keys[1],
        )?;
    }
    Ok(packets)
}

// A legacy-only directory does not contain the content-addressed unified trees or codebook.
fn has_unified_material(input: &VisitPath) -> anyhow::Result<bool> {
    for entry in std::fs::read_dir(input)? {
        let name = entry?.file_name();
        if name.to_str().is_some_and(|s| {
            [("document-", ".tree"), ("codebook-", ".bin")]
                .iter()
                .filter_map(|(prefix, suffix)| s.strip_prefix(prefix)?.strip_suffix(suffix))
                .any(|id| id.len() == 64 && id.bytes().all(|b| b.is_ascii_hexdigit()))
        }) {
            return Ok(true);
        }
    }
    Ok(false)
}

pub fn check_population_materials(
    data: &VisitPath,
    trusted: &TrustedSchemeSnapshotV3,
) -> anyhow::Result<()> {
    anyhow::ensure!(
        is_population_source(&trusted.signed.manifest),
        "expected population snapshot"
    );
    publication_packets(&data.join("bundles"), Some(trusted))?;
    Ok(())
}

fn packet_method(name: &std::ffi::OsStr) -> Option<u8> {
    VISIT_METHODS
        .iter()
        .chain(UNIFIED_METHODS.iter())
        .find_map(|(method, m)| {
            VISIT_STAGES
                .iter()
                .any(|s| name == std::ffi::OsStr::new(&format!("{m}.{s}.bin")))
                .then_some(*method)
        })
}

fn contains_public_extra(source: &VisitPath, target: &VisitPath) -> anyhow::Result<bool> {
    use std::fs;
    let kind = fs::symlink_metadata(source)?.file_type();
    if kind.is_dir() {
        if !target.is_dir() {
            return Ok(false);
        }
        for entry in fs::read_dir(source)? {
            let entry = entry?;
            if !contains_public_extra(&entry.path(), &target.join(entry.file_name()))? {
                return Ok(false);
            }
        }
        Ok(true)
    } else {
        anyhow::ensure!(
            kind.is_file(),
            "unexpected auxiliary entry: {}",
            source.display()
        );
        Ok(target.is_file()
            && fs::metadata(source)?.len() == fs::metadata(target)?.len()
            && gem_core::sha256_file(source)? == gem_core::sha256_file(target)?)
    }
}

// Merge ordinary auxiliary files into a private stage. Existing user files win on conflicts
// by refusing the entire transaction before the public directory is exchanged.
fn copy_public_extra(
    source: &VisitPath,
    target: &VisitPath,
    modes: &mut BTreeMap<std::path::PathBuf, std::fs::Permissions>,
) -> anyhow::Result<()> {
    use std::fs::{self, File};
    let kind = fs::symlink_metadata(source)?.file_type();
    let new_entry = !target.try_exists()?;
    if kind.is_dir() {
        if new_entry {
            fs::create_dir(target)?;
            modes.insert(target.to_owned(), fs::metadata(source)?.permissions());
        } else {
            anyhow::ensure!(
                target.is_dir(),
                "conflicting auxiliary directory: {}",
                target.display()
            );
        }
        for entry in fs::read_dir(source)? {
            let entry = entry?;
            copy_public_extra(&entry.path(), &target.join(entry.file_name()), modes)?;
        }
    } else {
        anyhow::ensure!(
            kind.is_file(),
            "unexpected auxiliary publication entry: {}",
            source.display()
        );
        if !new_entry {
            anyhow::ensure!(
                target.is_file()
                    && gem_core::sha256_file(source)? == gem_core::sha256_file(target)?,
                "conflicting auxiliary publication file: {}",
                source.display()
            );
            return Ok(());
        }
        fs::copy(source, target)?;
    }
    File::open(target)?.sync_all()?;
    Ok(())
}

// Only the private stage (or the old directory after exchange) is passed here.
fn remove_private_stage(stage: &VisitPath) -> std::io::Result<()> {
    use std::fs;
    match fs::remove_dir_all(stage) {
        Err(e) if e.kind() == std::io::ErrorKind::PermissionDenied => {
            #[cfg(unix)]
            for entry in walkdir::WalkDir::new(stage).follow_links(false) {
                use std::os::unix::fs::PermissionsExt;
                let entry = entry?;
                if entry.file_type().is_dir() {
                    let mut mode = entry.metadata()?.permissions();
                    mode.set_mode(mode.mode() | 0o700);
                    fs::set_permissions(entry.path(), mode)?;
                }
            }
            fs::remove_dir_all(stage)
        }
        result => result,
    }
}

fn install_publication(
    out: &VisitPath,
    packets: &BTreeMap<String, Vec<u8>>,
    restored_extras: Option<&VisitPath>,
    dataset: bool,
) -> anyhow::Result<()> {
    use std::fs::{self, File};
    let parent = out
        .parent()
        .filter(|p| !p.as_os_str().is_empty())
        .unwrap_or(VisitPath::new("."));
    fs::create_dir_all(parent)?;
    if let Some(dir) = restored_extras {
        let source = fs::canonicalize(dir)?;
        let output = fs::canonicalize(parent)?.join(
            out.file_name()
                .ok_or_else(|| anyhow::anyhow!("invalid output directory"))?,
        );
        anyhow::ensure!(
            fs::symlink_metadata(dir)?.is_dir()
                && !output.starts_with(&source)
                && !source.starts_with(&output),
            "overlapping or invalid auxiliary source"
        );
    }
    let directory = File::open(parent)?;
    // Origins take the shared side only while loading their in-memory snapshot.
    directory.lock()?;
    anyhow::ensure!(
        dataset || dataset_public_parent(out)?.is_none(),
        "dataset publication requires bound inputs"
    );
    let marker = parent.join(".published-dataset");
    let record_dataset = || -> std::io::Result<bool> {
        if !dataset {
            return Ok(false);
        }
        match File::create_new(&marker) {
            Ok(_) => Ok(true),
            Err(e) if e.kind() == std::io::ErrorKind::AlreadyExists && marker.is_file() => {
                Ok(false)
            }
            Err(e) => Err(e),
        }
    };
    let exists = out.try_exists()?;
    let mut extras = Vec::new();
    let mut identical = exists;
    if exists {
        let mut matching = 0;
        let mut auxiliary_dir = None;
        for entry in fs::read_dir(out)? {
            let entry = entry?;
            let name = entry.file_name();
            let kind = entry.file_type()?;
            anyhow::ensure!(
                kind.is_file() || kind.is_dir(),
                "unexpected publication entry: {:?}",
                name
            );
            if let Some(bytes) = name.to_str().and_then(|n| packets.get(n)) {
                anyhow::ensure!(kind.is_file(), "expected publication file: {:?}", name);
                matching += usize::from(
                    entry.metadata()?.len() == bytes.len() as u64
                        && fs::read(entry.path())? == *bytes,
                );
            } else if let Some(method) = packet_method(&name) {
                anyhow::ensure!(kind.is_file(), "expected publication file: {:?}", name);
                anyhow::ensure!(
                    !unified(method),
                    "incomplete publication would withdraw an active unified method"
                );
                identical = false; // A method from the previous publication is no longer present.
            } else {
                if kind.is_dir() && restored_extras.is_none() {
                    auxiliary_dir = Some(name.clone());
                }
                extras.push(name);
            }
        }
        identical &= matching == packets.len();
        if identical && restored_extras.is_none() {
            record_dataset()?;
            return Ok(());
        }
        if let Some(name) = auxiliary_dir {
            anyhow::bail!(
                "cannot replace publication containing auxiliary directory: {:?}",
                name
            );
        }
    }
    let mut incoming = Vec::new();
    if let Some(dir) = restored_extras {
        for entry in fs::read_dir(dir)? {
            let entry = entry?;
            let name = entry.file_name();
            anyhow::ensure!(
                name != "anchors.bin" && packet_method(&name).is_none(),
                "reserved public filename: {:?}",
                name
            );
            if identical {
                identical = contains_public_extra(&entry.path(), &out.join(&name))?;
            }
            incoming.push((entry.path(), name));
        }
        if identical {
            record_dataset()?;
            return Ok(());
        }
    }
    let stage = parent.join(format!(".visit-publish-{:032x}", rand::random::<u128>()));
    fs::create_dir(&stage)?;
    let mut committed = false;
    let mut new_marker = false;
    let install = (|| -> anyhow::Result<()> {
        let public_permissions = fs::metadata(if exists { out } else { &stage })?.permissions();
        #[cfg(unix)]
        use std::os::unix::fs::PermissionsExt;
        #[cfg(unix)]
        fs::set_permissions(&stage, fs::Permissions::from_mode(0o700))?;
        let mut modes = BTreeMap::new();
        for name in extras {
            copy_public_extra(&out.join(&name), &stage.join(&name), &mut modes)?;
        }
        for (path, name) in incoming {
            copy_public_extra(&path, &stage.join(name), &mut modes)?;
        }
        for (name, bytes) in packets {
            let mut file = File::create(stage.join(name))?;
            file.write_all(bytes)?;
            file.sync_all()?;
        }
        for (path, permissions) in modes.into_iter().rev() {
            fs::set_permissions(&path, permissions)?;
            File::open(path)?.sync_all()?;
        }
        fs::set_permissions(&stage, public_permissions)?;
        File::open(&stage)?.sync_all()?;
        new_marker = record_dataset()?;
        if exists {
            #[cfg(all(target_os = "linux", target_env = "gnu"))]
            {
                use nix::fcntl::{RenameFlags, renameat2};
                renameat2(
                    &directory,
                    stage.file_name().unwrap(),
                    &directory,
                    out.file_name().unwrap(),
                    RenameFlags::RENAME_EXCHANGE,
                )?;
            }
            #[cfg(not(all(target_os = "linux", target_env = "gnu")))]
            anyhow::bail!("atomic directory exchange requires the Linux GNU runtime");
        } else {
            fs::rename(&stage, out)?;
        }
        committed = true;
        if let Err(error) = directory.sync_all() {
            eprintln!("publication installed, directory sync failed: {error}");
        }
        Ok(())
    })();
    if new_marker && !committed {
        fs::remove_file(marker)?;
    }
    // After exchange this private name holds the previous complete publication.
    if stage.exists() {
        if let Err(error) = remove_private_stage(&stage) {
            if committed {
                eprintln!(
                    "publication installed, private stage cleanup failed at {}: {error}",
                    stage.display()
                );
            } else {
                return Err(error.into());
            }
        }
    }
    install
}
pub struct VisitClient {
    pub(super) address: VisitAddress,
    dataset_route: String,
    pub(super) ca: X509,
    pub(super) certificate_hash: Vec<u8>,
    pub(super) token: String,
    pub(super) keys: [[u8; 32]; 2],
}
fn read_visit_headers(reader: &mut impl VisitBufRead, id: &str) -> anyhow::Result<(usize, u64)> {
    let mut headers = reader.take(8192);
    let mut line = String::new();
    headers.read_line(&mut line)?;
    anyhow::ensure!(
        line.ends_with('\n')
            && (line.starts_with("HTTP/1.0 200 ") || line.starts_with("HTTP/1.1 200 ")),
        "owner HTTP status"
    );
    let mut length = None;
    let mut receipt = false;
    loop {
        line.clear();
        headers.read_line(&mut line)?;
        anyhow::ensure!(line.ends_with('\n'), "owner response headers");
        if line == "\r\n" {
            break;
        }
        if let Some((key, value)) = line.split_once(':') {
            if key.eq_ignore_ascii_case("Content-Length") {
                anyhow::ensure!(length.is_none());
                length = Some(value.trim().parse::<usize>()?);
            }
            if key.eq_ignore_ascii_case("X-Visit") {
                anyhow::ensure!(!receipt && value.trim() == id);
                receipt = true;
            }
        }
    }
    let len = length.ok_or_else(|| anyhow::anyhow!("owner response size"))?;
    anyhow::ensure!(
        receipt && (1..=32768).contains(&len),
        "owner response binding"
    );
    Ok((len, 8192 - headers.limit()))
}
impl VisitClient {
    pub fn open(root: &VisitPath) -> anyhow::Result<Self> {
        let config: serde_json::Value =
            serde_json::from_slice(&std::fs::read(root.join("connection.json"))?)?;
        anyhow::ensure!(config["tls_name"] == VISIT_HOST);
        let dataset_route = config["dataset_route"]
            .as_str()
            .unwrap_or("lotte-pooled-dev");
        anyhow::ensure!(matches!(
            dataset_route,
            "lotte-pooled-dev" | "msmarco128" | "msmarco1024"
        ));
        let address = config["address"]
            .as_str()
            .ok_or_else(|| anyhow::anyhow!("digest address"))?
            .parse()?;
        let ca = X509::from_pem(&std::fs::read(root.join("source.pem"))?)?;
        let certificate_hash = ca.digest(openssl::hash::MessageDigest::sha256())?.to_vec();
        let token = std::fs::read_to_string(root.join("auth-token"))?
            .trim()
            .to_owned();
        anyhow::ensure!(token.len() == 64 && token.chars().all(|c| c.is_ascii_hexdigit()));
        let keys = visit_keys(&std::fs::read(root.join("anchors.bin"))?)?;
        Ok(Self {
            address,
            dataset_route: dataset_route.to_owned(),
            ca,
            certificate_hash,
            token,
            keys,
        })
    }
    pub(super) fn fetch(
        &self,
        policy: u8,
        stage: usize,
    ) -> anyhow::Result<(VisitTrust, serde_json::Value)> {
        let begin = Instant::now();
        let name = visit_method(policy)?;
        let scope = VISIT_STAGES
            .get(stage)
            .ok_or_else(|| anyhow::anyhow!("bad scope"))?;
        let id = hex::encode(rand::random::<[u8; 16]>());
        let mut store = X509StoreBuilder::new()?;
        store.add_cert(self.ca.clone())?;
        let mut context = SslContext::builder(SslMethod::tls_client())?;
        context.set_min_proto_version(Some(SslVersion::TLS1_3))?;
        context.set_max_proto_version(Some(SslVersion::TLS1_3))?;
        context.set_options(SslOptions::NO_TICKET);
        context.set_session_cache_mode(SslSessionCacheMode::OFF);
        context.set_cert_store(store.build());
        context.set_verify(SslVerifyMode::PEER);
        let mut session = Ssl::new(&context.build())?;
        session.set_hostname(VISIT_HOST)?;
        session.param_mut().set_host(VISIT_HOST)?;
        let timeout = std::time::Duration::from_secs(8);
        let tcp = VisitTcp::connect_timeout(&self.address, timeout)?;
        tcp.set_nodelay(true)?;
        tcp.set_read_timeout(Some(timeout))?;
        tcp.set_write_timeout(Some(timeout))?;
        let mut tls = SslStream::new(session, tcp)?;
        tls.connect()?;
        anyhow::ensure!(
            tls.ssl().version_str() == "TLSv1.3"
                && !tls.ssl().session_reused()
                && tls.ssl().verify_result() == openssl::x509::X509VerifyResult::OK,
            "fresh TLS peer"
        );
        let peer = tls
            .ssl()
            .peer_certificate()
            .ok_or_else(|| anyhow::anyhow!("source certificate"))?;
        anyhow::ensure!(
            peer.digest(openssl::hash::MessageDigest::sha256())?
                .as_ref()
                == self.certificate_hash.as_slice(),
            "source identity"
        );
        let connected = Instant::now();
        let request = format!(
            "GET /{}/{name}/{scope} HTTP/1.0\r\nHost: {VISIT_HOST}\r\nAuthorization: Bearer {}\r\nX-Visit: {id}\r\nConnection: close\r\n\r\n",
            self.dataset_route, self.token
        );
        tls.write_all(request.as_bytes())?;
        tls.flush()?;
        let mut response = std::io::BufReader::new(tls);
        let (len, header_bytes) = read_visit_headers(&mut response, &id)?;
        let mut body = vec![0; len];
        response.read_exact(&mut body)?;
        let received = Instant::now();
        let trust = verify_visit(&body, &self.keys, policy, stage)?;
        let verified = Instant::now();
        let ms = |a: Instant, b: Instant| b.duration_since(a).as_secs_f64() * 1000.;
        Ok((
            trust,
            serde_json::json!({"id":id,"tls":"TLSv1.3","session_reused":false,"origin_verified":true,
            "source_manifests":1,"layout_manifests":usize::from(unified(policy)),"stage_manifests":if unified(policy){0}else if stage==3{3}else{1},"receipt_checked":true,
            "connect_tls_ms":ms(begin,connected),"http_ms":ms(connected,received),"verify_derive_ms":ms(received,verified),
            "http_request_bytes":request.len(),"http_header_bytes":header_bytes,"payload_bytes":len,"body_sha256":hex::encode(openssl::sha::sha256(&body))}),
        ))
    }
}

#[cfg(test)]
mod tests {
    use super::read_visit_headers;
    use std::io::Cursor;

    #[test]
    fn status_and_headers_share_one_byte_budget() {
        let prefix = "HTTP/1.0 200 OK\r\nContent-Length: 1\r\nX-Visit: a\r\nPad: ";
        for size in [8192, 8193] {
            let packet = format!("{prefix}{}\r\n\r\nx", "p".repeat(size - prefix.len() - 4));
            let mut reader = Cursor::new(packet.as_bytes());
            let result = read_visit_headers(&mut reader, "a");
            if size == 8192 {
                assert_eq!(result.unwrap(), (1, 8192));
            } else {
                assert!(result.is_err());
            }
            assert_eq!(reader.position(), 8192);
        }
        for prefix in ["HTTP/1.0 200 ", "HTTP/1.0 200 OK\r\nFoo: "] {
            let mut reader = Cursor::new(format!("{prefix}{}", "p".repeat(9000)));
            assert!(read_visit_headers(&mut reader, "a").is_err());
            assert_eq!(reader.position(), 8192);
        }
    }
}
