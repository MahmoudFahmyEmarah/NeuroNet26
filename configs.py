# Kafka Configuration
class KafkaConfigs:
    KAFKA_BROKER_URL = "kafka-controller-0.kafka-controller-headless.kafka-ns.svc.cluster.local:9092"
    KAFKA_CONSUMER_TOPIC ='prod-ducting-recommendations'
    KAFKA_PRODUCER_TOPIC ='prod-ducting-recommendations'
    KAFKA_CONSUMER_CONFIG = {
        'security_protocol':'SASL_PLAINTEXT',
        'sasl_mechanism':'PLAIN',
        'sasl_plain_username':'testuser',
        'sasl_plain_password':'TestUser123#'
    }
