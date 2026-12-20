//! AQL queue-ring publication ordering. Each chunk writes packet bodies (bytes `4..64`, leaving the
//! slot's `HSA_PACKET_TYPE_INVALID` header untouched), fences those body stores, publishes each
//! 32-bit `header | (setup << 16)` word in reverse order, and then rings the doorbell.

/// Publish `packet_count` packets through `sink` into a ring of `queue_size` slots (a power of two), in
/// chunks of at most half the ring. Returns the number of physical submissions (doorbell rings).
pub(crate) fn publish_chunks<S: AqlChunkSink>(
    packet_count: usize,
    queue_size: u64,
    sink: &mut S,
) -> Result<usize, S::Error> {
    let mask = queue_size - 1;
    let chunk_size = chunk_capacity(queue_size);
    let mut physical_submissions = 0;

    for chunk_start in (0..packet_count).step_by(chunk_size) {
        let chunk_end = (chunk_start + chunk_size).min(packet_count);
        let chunk_n = chunk_end - chunk_start;
        let write_index = sink.reserve(chunk_n)?;
        sink.wait_for_space(write_index, chunk_n, queue_size)?;

        for offset in 0..chunk_n {
            let packet_index = chunk_start + offset;
            let slot_index = (write_index + offset as u64) & mask;
            sink.write_body(packet_index, slot_index, packet_index == packet_count - 1)?;
        }

        sink.fence_bodies();

        for offset in (0..chunk_n).rev() {
            let packet_index = chunk_start + offset;
            let slot_index = (write_index + offset as u64) & mask;
            sink.publish_header(packet_index, slot_index)?;
        }

        sink.ring_doorbell(write_index + chunk_n as u64 - 1)?;
        physical_submissions += 1;
    }

    Ok(physical_submissions)
}

/// The most packets one physical submission holds in a ring of `queue_size` slots: half the ring.
pub(crate) fn chunk_capacity(queue_size: u64) -> usize {
    (queue_size / 2).max(1) as usize
}

pub(crate) trait AqlChunkSink {
    type Error;

    fn reserve(&mut self, packet_count: usize) -> Result<u64, Self::Error>;
    fn wait_for_space(
        &mut self,
        write_index: u64,
        packet_count: usize,
        queue_size: u64,
    ) -> Result<(), Self::Error>;
    fn write_body(
        &mut self,
        packet_index: usize,
        slot_index: u64,
        is_final_packet: bool,
    ) -> Result<(), Self::Error>;
    fn fence_bodies(&mut self);
    fn publish_header(&mut self, packet_index: usize, slot_index: u64) -> Result<(), Self::Error>;
    fn ring_doorbell(&mut self, packet_index: u64) -> Result<(), Self::Error>;
}

#[cfg(test)]
mod tests {
    use std::collections::VecDeque;
    use std::convert::Infallible;

    use super::*;

    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    enum Event {
        Reserve(usize),
        Body {
            packet: usize,
            slot: u64,
            final_packet: bool,
        },
        BodyFence,
        Header {
            packet: usize,
            slot: u64,
        },
        Doorbell(u64),
    }

    struct RecordingSink {
        reservations: VecDeque<u64>,
        events: Vec<Event>,
    }

    impl RecordingSink {
        fn new(reservations: impl IntoIterator<Item = u64>) -> Self {
            Self {
                reservations: reservations.into_iter().collect(),
                events: Vec::new(),
            }
        }
    }

    impl AqlChunkSink for RecordingSink {
        type Error = Infallible;

        fn reserve(&mut self, packet_count: usize) -> Result<u64, Self::Error> {
            self.events.push(Event::Reserve(packet_count));
            Ok(self
                .reservations
                .pop_front()
                .expect("missing test reservation"))
        }

        fn wait_for_space(
            &mut self,
            _write_index: u64,
            _packet_count: usize,
            _queue_size: u64,
        ) -> Result<(), Self::Error> {
            Ok(())
        }

        fn write_body(
            &mut self,
            packet_index: usize,
            slot_index: u64,
            is_final_packet: bool,
        ) -> Result<(), Self::Error> {
            self.events.push(Event::Body {
                packet: packet_index,
                slot: slot_index,
                final_packet: is_final_packet,
            });
            Ok(())
        }

        fn fence_bodies(&mut self) {
            self.events.push(Event::BodyFence);
        }

        fn publish_header(
            &mut self,
            packet_index: usize,
            slot_index: u64,
        ) -> Result<(), Self::Error> {
            self.events.push(Event::Header {
                packet: packet_index,
                slot: slot_index,
            });
            Ok(())
        }

        fn ring_doorbell(&mut self, packet_index: u64) -> Result<(), Self::Error> {
            self.events.push(Event::Doorbell(packet_index));
            Ok(())
        }
    }

    /// Three packets in a four-slot ring: two chunks, each writing its bodies, then its headers in
    /// reverse, then ringing the doorbell at its last slot; only the last packet is final, and the slot
    /// index wraps. Mutation: publish headers in forward order in `publish_chunks`.
    #[test]
    fn each_chunk_writes_bodies_then_reverse_headers_then_rings() {
        let mut sink = RecordingSink::new([3, 5]);

        let submissions = publish_chunks(3, 4, &mut sink).unwrap();

        assert_eq!(submissions, 2);
        assert_eq!(
            sink.events,
            vec![
                Event::Reserve(2),
                Event::Body {
                    packet: 0,
                    slot: 3,
                    final_packet: false,
                },
                Event::Body {
                    packet: 1,
                    slot: 0,
                    final_packet: false,
                },
                Event::BodyFence,
                Event::Header { packet: 1, slot: 0 },
                Event::Header { packet: 0, slot: 3 },
                Event::Doorbell(4),
                Event::Reserve(1),
                Event::Body {
                    packet: 2,
                    slot: 1,
                    final_packet: true,
                },
                Event::BodyFence,
                Event::Header { packet: 2, slot: 1 },
                Event::Doorbell(5),
            ]
        );
    }

    #[test]
    fn empty_replay_has_no_reservation_or_publication() {
        let mut sink = RecordingSink::new([]);

        let submissions = publish_chunks(0, 8, &mut sink).unwrap();

        assert_eq!(submissions, 0);
        assert!(sink.events.is_empty());
    }

    #[test]
    fn admitted_359_packet_graph_reports_one_successful_production_submission() {
        let mut sink = RecordingSink::new([17]);

        let submissions = publish_chunks(359, 1_024, &mut sink).unwrap();

        assert_eq!(submissions, 1);
        assert_eq!(
            sink.events
                .iter()
                .filter(|event| matches!(event, Event::Doorbell(_)))
                .count(),
            1
        );
        assert_eq!(sink.events.last(), Some(&Event::Doorbell(375)));
    }
}
