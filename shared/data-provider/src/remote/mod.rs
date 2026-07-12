#[cfg(feature = "legacy-iroh")]
mod client;
#[cfg(feature = "legacy-iroh")]
mod server;
mod shared;
#[cfg(feature = "legacy-iroh")]
mod tui;

#[cfg(feature = "legacy-iroh")]
pub use client::DataProviderTcpClient;
#[cfg(feature = "legacy-iroh")]
pub use server::DataProviderTcpServer;
#[cfg(feature = "legacy-iroh")]
pub use tui::DataServerTui;
